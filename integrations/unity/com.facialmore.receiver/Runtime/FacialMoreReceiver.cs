using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

namespace FacialMore
{
    /// <summary>
    /// Receives the Facial More hub stream (FMO over UDP, see protocol/FMO.md) and drives
    /// blendshapes by name, plus optional head and eye transforms.
    /// Run the hub on the PC: python -m facialmore --host &lt;phone ip&gt; hub
    /// </summary>
    [DisallowMultipleComponent]
    public class FacialMoreReceiver : MonoBehaviour
    {
        [Tooltip("UDP port the hub sends to.")]
        public int port = 39550;

        [Tooltip("Renderers whose blendshapes are driven. Blendshapes are matched to channels by name.")]
        public SkinnedMeshRenderer[] targets = new SkinnedMeshRenderer[0];

        [Tooltip("Channel value 1.0 maps to this blendshape weight.")]
        public float weightScale = 100f;

        [Header("Head and eyes (optional)")]
        public Transform head;
        [Range(0f, 1f)] public float headRotationWeight = 1f;
        public bool applyHeadPosition = false;
        public Transform leftEye;
        public Transform rightEye;

        const int HeaderSize = 24;
        const int PoseFloats = 15;

        readonly object _lock = new object();
        UdpClient _udp;
        Thread _thread;
        volatile bool _running;

        // written by the receive thread under _lock
        string[] _rxNames = new string[0];
        uint _rxSchemaId;
        bool _rxHasSchema;
        float[] _rxValues = new float[0];
        readonly float[] _rxPose = new float[PoseFloats];
        bool _rxTracked;
        int _rxVersion;

        // main thread
        string[] _names = new string[0];
        float[] _values = new float[0];
        readonly float[] _pose = new float[PoseFloats];
        uint _schemaId;
        bool _hasSchema;
        int _version;
        int[][] _maps = new int[0][];
        bool _mapsDirty = true;
        readonly Dictionary<string, int> _index = new Dictionary<string, int>();
        Quaternion _headBaseRot, _leftEyeBaseRot, _rightEyeBaseRot;
        Vector3 _headBasePos;

        public bool IsTracked { get; private set; }
        public int PacketsReceived { get; private set; }
        public IReadOnlyList<string> ChannelNames { get { return _names; } }

        /// <summary>Latest value of a channel by its exact name, or 0 if it is not in the stream.</summary>
        public float GetChannel(string channelName)
        {
            int i;
            return _index.TryGetValue(channelName, out i) && i < _values.Length ? _values[i] : 0f;
        }

        void OnEnable()
        {
            if (head != null) { _headBaseRot = head.localRotation; _headBasePos = head.localPosition; }
            if (leftEye != null) _leftEyeBaseRot = leftEye.localRotation;
            if (rightEye != null) _rightEyeBaseRot = rightEye.localRotation;
            _mapsDirty = true;
            try
            {
                _udp = new UdpClient(new IPEndPoint(IPAddress.Any, port));
                _udp.Client.ReceiveTimeout = 200;
            }
            catch (SocketException e)
            {
                Debug.LogError("FacialMore: cannot open UDP port " + port + ": " + e.Message, this);
                _udp = null;
                return;
            }
            _running = true;
            _thread = new Thread(ReceiveLoop) { IsBackground = true, Name = "FacialMoreReceiver" };
            _thread.Start();
        }

        void OnDisable()
        {
            _running = false;
            if (_udp != null) { _udp.Close(); _udp = null; }
            if (_thread != null) { _thread.Join(500); _thread = null; }
        }

        void OnValidate()
        {
            _mapsDirty = true;
        }

        void ReceiveLoop()
        {
            var remote = new IPEndPoint(IPAddress.Any, 0);
            while (_running)
            {
                byte[] p;
                try { p = _udp.Receive(ref remote); }
                catch (SocketException) { continue; }
                catch (ObjectDisposedException) { return; }
                catch (NullReferenceException) { return; }
                if (p.Length < HeaderSize || p[0] != (byte)'F' || p[1] != (byte)'M' || p[2] != (byte)'O' || p[3] != (byte)'1') continue;
                int kind = p[4];
                bool tracked = p[5] != 0;
                int count = BitConverter.ToUInt16(p, 6);
                uint sid = BitConverter.ToUInt32(p, 8);
                int off = HeaderSize;
                if (kind == 1)
                {
                    lock (_lock) { if (_rxHasSchema && sid == _rxSchemaId) continue; }
                    var names = new string[count];
                    bool ok = true;
                    for (int i = 0; i < count; i++)
                    {
                        if (off >= p.Length) { ok = false; break; }
                        int n = p[off];
                        if (off + 1 + n > p.Length) { ok = false; break; }
                        names[i] = Encoding.UTF8.GetString(p, off + 1, n);
                        off += 1 + n;
                    }
                    if (!ok) continue;
                    lock (_lock) { _rxNames = names; _rxSchemaId = sid; _rxHasSchema = true; _rxVersion++; }
                }
                else if (kind == 2)
                {
                    if (p.Length < off + 4 * (PoseFloats + count)) continue;
                    lock (_lock)
                    {
                        if (!_rxHasSchema || sid != _rxSchemaId) continue;
                        if (_rxValues.Length != count) _rxValues = new float[count];
                        Buffer.BlockCopy(p, off, _rxPose, 0, 4 * PoseFloats);
                        Buffer.BlockCopy(p, off + 4 * PoseFloats, _rxValues, 0, 4 * count);
                        _rxTracked = tracked;
                        _rxVersion++;
                    }
                }
            }
        }

        void Update()
        {
            bool tracked;
            lock (_lock)
            {
                if (_rxVersion == _version) return;
                PacketsReceived += _rxVersion - _version;
                _version = _rxVersion;
                if (!_hasSchema || _schemaId != _rxSchemaId || !ReferenceEquals(_names, _rxNames))
                {
                    _names = _rxNames; _schemaId = _rxSchemaId; _hasSchema = _rxHasSchema;
                    _index.Clear();
                    for (int i = 0; i < _names.Length; i++) _index[_names[i]] = i;
                    _mapsDirty = true;
                }
                if (_values.Length != _rxValues.Length) _values = new float[_rxValues.Length];
                Array.Copy(_rxValues, _values, _values.Length);
                Array.Copy(_rxPose, _pose, PoseFloats);
                tracked = _rxTracked;
            }
            IsTracked = tracked;
            if (!tracked || _values.Length != _names.Length) return;
            if (_mapsDirty) RebuildMaps();

            for (int t = 0; t < targets.Length; t++)
            {
                var smr = targets[t];
                if (smr == null) continue;
                var map = _maps[t];
                for (int b = 0; b < map.Length; b++)
                {
                    int ch = map[b];
                    if (ch >= 0) smr.SetBlendShapeWeight(b, _values[ch] * weightScale);
                }
            }

            // ARKit is right-handed, Unity left-handed: flip Z.
            if (head != null)
            {
                var q = new Quaternion(-_pose[3], -_pose[4], _pose[5], _pose[6]);
                head.localRotation = _headBaseRot * Quaternion.Slerp(Quaternion.identity, q, headRotationWeight);
                if (applyHeadPosition) head.localPosition = _headBasePos + new Vector3(_pose[0], _pose[1], -_pose[2]);
            }
            if (leftEye != null) leftEye.localRotation = _leftEyeBaseRot * new Quaternion(-_pose[7], -_pose[8], _pose[9], _pose[10]);
            if (rightEye != null) rightEye.localRotation = _rightEyeBaseRot * new Quaternion(-_pose[11], -_pose[12], _pose[13], _pose[14]);
        }

        void RebuildMaps()
        {
            var byNorm = new Dictionary<string, int>();
            for (int i = 0; i < _names.Length; i++) byNorm[Normalize(_names[i])] = i;
            _maps = new int[targets.Length][];
            for (int t = 0; t < targets.Length; t++)
            {
                var smr = targets[t];
                var mesh = smr != null ? smr.sharedMesh : null;
                int n = mesh != null ? mesh.blendShapeCount : 0;
                var map = new int[n];
                for (int b = 0; b < n; b++)
                {
                    int ch;
                    map[b] = byNorm.TryGetValue(Normalize(mesh.GetBlendShapeName(b)), out ch) ? ch : -1;
                }
                _maps[t] = map;
            }
            _mapsDirty = false;
        }

        /// <summary>jawOpen / JawOpen / jaw_open / eyeBlink_L / body.eyeBlinkLeft -> one comparable key.</summary>
        public static string Normalize(string name)
        {
            string n = name.Trim();
            int dot = n.LastIndexOf('.');
            if (dot >= 0 && dot < n.Length - 2) n = n.Substring(dot + 1);   // "blendShape1.jawOpen"
            n = n.ToLowerInvariant().Replace(" ", "");
            if (n.EndsWith("_l") || n.EndsWith(".l")) n = n.Substring(0, n.Length - 2) + "left";
            else if (n.EndsWith("_r") || n.EndsWith(".r")) n = n.Substring(0, n.Length - 2) + "right";
            return n.Replace("_", "").Replace(".", "").Replace("-", "");
        }
    }
}
