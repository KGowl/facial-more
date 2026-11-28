package com.facialmore.capture

import org.json.JSONObject
import java.io.DataInputStream
import java.io.IOException
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/** TCP server the PC connects to. */
class StreamServer(private val port: Int = Fmp.PORT) {
    /** Messages every new client receives first (HELLO, ...). */
    @Volatile
    var preamble: () -> List<ByteArray> = { emptyList() }

    @Volatile
    var onConfig: (JSONObject) -> Unit = {}

    @Volatile
    var onClientCount: (Int) -> Unit = {}

    private val clients = CopyOnWriteArrayList<Client>()

    @Volatile
    private var running = false

    @Volatile
    private var server: ServerSocket? = null

    fun start() {
        if (running) return
        running = true
        thread(name = "fmp-accept", isDaemon = true) { acceptLoop() }
    }

    fun stop() {
        running = false
        try {
            server?.close()
        } catch (_: IOException) {
        }
        for (c in clients) c.close()
    }

    private fun acceptLoop() {
        try {
            val s = ServerSocket()
            s.reuseAddress = true
            s.bind(InetSocketAddress(port))
            server = s
            appLog("listening on port $port")
            while (running) {
                val sock = s.accept()
                sock.tcpNoDelay = true
                val c = Client(sock)
                for (m in preamble()) c.send(m, false)
                clients.add(c)
                onClientCount(clients.size)
                c.start()
                appLog("client connected: ${sock.inetAddress.hostAddress}")
            }
        } catch (e: IOException) {
            if (running) appLog("server error: ${e.message}")
        }
    }

    /**
     * droppable frames are skipped for a client whose queue is backed up (slow Wi-Fi),
     * so latency stays bounded instead of growing.
     */
    fun broadcast(data: ByteArray, droppable: Boolean) {
        for (c in clients) c.send(data, droppable)
    }

    private inner class Client(private val sock: Socket) {
        private val queue = ArrayBlockingQueue<ByteArray>(64)

        @Volatile
        private var closed = false

        fun send(data: ByteArray, droppable: Boolean) {
            if (closed) return
            if (droppable && queue.size > 6) return
            if (!queue.offer(data)) close()
        }

        fun start() {
            thread(name = "fmp-write", isDaemon = true) {
                try {
                    val out = sock.getOutputStream()
                    while (!closed) {
                        val data = queue.poll(500, TimeUnit.MILLISECONDS) ?: continue
                        out.write(data)
                        out.flush()
                    }
                } catch (_: IOException) {
                } catch (_: InterruptedException) {
                }
                close()
            }
            thread(name = "fmp-read", isDaemon = true) {
                try {
                    val input = DataInputStream(sock.getInputStream())
                    val header = ByteArray(Fmp.HEADER_SIZE)
                    while (!closed) {
                        input.readFully(header)
                        val h = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
                        if (header[0] != Fmp.MAGIC[0] || header[1] != Fmp.MAGIC[1] ||
                            header[2] != Fmp.MAGIC[2] || header[3] != Fmp.MAGIC[3]
                        ) break
                        val type = header[4].toInt() and 0xFF
                        val seq = h.getInt(8)
                        val length = h.getInt(20)
                        if (length < 0 || length > Fmp.MAX_PAYLOAD) break
                        val payload = ByteArray(length)
                        input.readFully(payload)
                        handle(type, seq, payload)
                    }
                } catch (_: IOException) {
                }
                close()
            }
        }

        private fun handle(type: Int, seq: Int, payload: ByteArray) {
            when (type) {
                Fmp.PING -> send(Fmp.frame(Fmp.PONG, payload, seq), false)
                Fmp.CONFIG -> try {
                    onConfig(JSONObject(String(payload, Charsets.UTF_8)))
                } catch (_: Exception) {
                }
            }
        }

        fun close() {
            if (closed) return
            closed = true
            try {
                sock.close()
            } catch (_: IOException) {
            }
            clients.remove(this)
            onClientCount(clients.size)
            appLog("client disconnected (${clients.size} left)")
        }
    }
}
