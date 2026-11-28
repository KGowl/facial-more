package com.facialmore.capture

import android.os.SystemClock
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** FMP v1 wire format. See protocol/FMP.md — keep in sync with pc/facialmore/protocol.py. */
object Fmp {
    const val PORT = 39540
    const val HEADER_SIZE = 24
    const val MAX_PAYLOAD = 1 shl 20

    const val HELLO = 1
    const val TOPOLOGY = 2
    const val FACE = 3
    const val LOG = 7
    const val IMAGE = 8
    const val CONFIG = 16
    const val PING = 17
    const val PONG = 18

    val MAGIC = byteArrayOf(0x46, 0x4D, 0x50, 0x31) // "FMP1"

    /** Monotonic clock, seconds. Every timestamp the app sends uses this clock. */
    fun now(): Double = SystemClock.elapsedRealtimeNanos() / 1e9

    fun frame(type: Int, payload: ByteArray, seq: Int = 0, timestamp: Double = now(), flags: Int = 0): ByteArray {
        val b = ByteBuffer.allocate(HEADER_SIZE + payload.size).order(ByteOrder.LITTLE_ENDIAN)
        b.put(MAGIC)
        b.put(type.toByte())
        b.put(flags.toByte())
        b.putShort(0)
        b.putInt(seq)
        b.putDouble(timestamp)
        b.putInt(payload.size)
        b.put(payload)
        return b.array()
    }
}

/** Logs go to logcat, the on-screen log and (as FMP LOG messages) to the PC. */
object AppLog {
    @Volatile
    var sink: ((String) -> Unit)? = null
}

fun appLog(message: String) {
    Log.i("FacialMore", message)
    AppLog.sink?.invoke(message)
}
