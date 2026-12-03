package com.abras.track.core

import java.lang.reflect.InvocationTargetException
import java.nio.FloatBuffer

/** Dense row-major float32 tensor with an explicit shape. */
class FloatTensor(val shape: LongArray, val data: FloatArray) {
    init {
        require(shape.isNotEmpty() && shape.all { it > 0 }) {
            "invalid tensor shape ${shape.contentToString()}"
        }
        var expected = 1L
        for (dimension in shape) expected *= dimension
        require(expected == data.size.toLong()) {
            "shape ${shape.contentToString()} needs $expected values, got ${data.size}"
        }
        require(data.all { it.isFinite() }) { "tensor contains a non-finite value" }
    }
}

/**
 * Model-agnostic float32 inference boundary. The ONNX Runtime AAR is declared in
 * `app/build.gradle.kts`; [ReflectiveOrtModelRunner] still binds `ai.onnxruntime.*` by
 * reflection so the JVM unit tests, which cannot load the Android native library, fall
 * back cleanly instead of failing class initialization.
 */
interface ModelRunner : AutoCloseable {
    val inputNames: List<String>
    val outputNames: List<String>

    /** Run [input] through the named input and return every output tensor by name. */
    fun run(inputName: String, input: FloatTensor): Map<String, FloatTensor>

    override fun close() = Unit
}

/** The model is missing from the assets, or the runtime that would execute it is absent. */
class ModelUnavailableException(message: String, cause: Throwable? = null) :
    Exception(message, cause)

/** The model is present but its documented tensor contract was violated at run time. */
class ModelRunException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * ONNX Runtime runner bound by reflection.
 *
 * Reflection keeps the build honest if the AAR is removed, and keeps the JVM unit tests
 * runnable: the Android native library cannot load on the JVM, so a direct reference would
 * fail at class initialization. With the AAR on the classpath this is a real runner: it
 * creates the session from the asset bytes, queries the graph's input/output names, and
 * copies float32 outputs out. Without it, construction fails with
 * [ModelUnavailableException] naming the exact dependency line, and
 * [PoseEstimatorFactory] falls back to [IdentityPoseEstimator].
 */
class ReflectiveOrtModelRunner private constructor(
    private val envClass: Class<*>,
    private val sessionClass: Class<*>,
    private val tensorClass: Class<*>,
    private val env: Any,
    private val session: Any,
    override val inputNames: List<String>,
    override val outputNames: List<String>,
) : ModelRunner {

    private val runMethod = sessionClass.getMethod("run", Map::class.java)
    private val createTensorMethod = tensorClass.getMethod(
        "createTensor",
        envClass,
        FloatBuffer::class.java,
        LongArray::class.java,
    )
    private val getFloatBufferMethod = tensorClass.getMethod("getFloatBuffer")
    private val getInfoMethod = tensorClass.getMethod("getInfo")
    private val getShapeMethod = Class.forName("ai.onnxruntime.TensorInfo").getMethod("getShape")

    override fun run(inputName: String, input: FloatTensor): Map<String, FloatTensor> {
        if (inputName !in inputNames) {
            throw ModelRunException("model has no input '$inputName' (inputs=$inputNames)")
        }
        val tensor = try {
            createTensorMethod.invoke(null, env, FloatBuffer.wrap(input.data), input.shape)
        } catch (e: InvocationTargetException) {
            throw ModelRunException("createTensor failed: ${rootMessage(e)}", e.targetException)
        } catch (e: ReflectiveOperationException) {
            throw ModelRunException("createTensor is not usable: ${e.message}", e)
        }
        var result: Any? = null
        try {
            result = try {
                runMethod.invoke(session, mapOf(inputName to tensor))
            } catch (e: InvocationTargetException) {
                throw ModelRunException("inference failed: ${rootMessage(e)}", e.targetException)
            }
            val outputs = LinkedHashMap<String, FloatTensor>()
            val iterator = (result as Iterable<*>).iterator()
            while (iterator.hasNext()) {
                val entry = iterator.next() as Map.Entry<*, *>
                val name = entry.key as String
                val value = entry.value ?: continue
                if (!tensorClass.isInstance(value)) {
                    throw ModelRunException("output '$name' is not a float tensor")
                }
                val shape = try {
                    getShapeMethod.invoke(getInfoMethod.invoke(value)) as LongArray
                } catch (e: InvocationTargetException) {
                    throw ModelRunException(
                        "cannot read shape of output '$name': ${rootMessage(e)}",
                        e.targetException,
                    )
                }
                val buffer = try {
                    getFloatBufferMethod.invoke(value) as FloatBuffer
                } catch (e: InvocationTargetException) {
                    throw ModelRunException(
                        "output '$name' is not float32: ${rootMessage(e)}",
                        e.targetException,
                    )
                }
                val data = FloatArray(buffer.remaining())
                buffer.get(data)
                outputs[name] = FloatTensor(shape, data)
            }
            return outputs
        } finally {
            closeQuietly(result)
            closeQuietly(tensor)
        }
    }

    override fun close() {
        closeQuietly(session)
    }

    companion object {
        private const val ORT_DEPENDENCY =
            "com.microsoft.onnxruntime:onnxruntime-android:1.20.0"

        /** Create a session from the bytes of an `.onnx` asset. */
        fun fromBytes(model: ByteArray): ReflectiveOrtModelRunner {
            require(model.isNotEmpty()) { "model file is empty" }
            val envClass: Class<*>
            val sessionClass: Class<*>
            val optionsClass: Class<*>
            val tensorClass: Class<*>
            try {
                envClass = Class.forName("ai.onnxruntime.OrtEnvironment")
                sessionClass = Class.forName("ai.onnxruntime.OrtSession")
                optionsClass = Class.forName("ai.onnxruntime.OrtSession\$SessionOptions")
                tensorClass = Class.forName("ai.onnxruntime.OnnxTensor")
            } catch (e: ClassNotFoundException) {
                throw ModelUnavailableException(
                    "ONNX Runtime is not on the classpath. Add " +
                        "implementation(\"$ORT_DEPENDENCY\") to app/build.gradle.kts " +
                        "(see assets/models/README.md); models alone are not executable.",
                    e,
                )
            } catch (e: LinkageError) {
                throw ModelUnavailableException(
                    "ONNX Runtime native library did not load: ${e.message}",
                    e,
                )
            }
            try {
                val env = envClass.getMethod("getEnvironment").invoke(null)
                val options = optionsClass.getConstructor().newInstance()
                val createSession = try {
                    envClass.getMethod("createSession", ByteArray::class.java, optionsClass)
                } catch (_: NoSuchMethodException) {
                    envClass.getMethod("createSession", ByteArray::class.java)
                }
                val session = if (createSession.parameterCount == 2) {
                    createSession.invoke(env, model, options)
                } else {
                    createSession.invoke(env, model)
                }
                val inputs = (sessionClass.getMethod("getInputNames").invoke(session) as Set<*>)
                    .map { it as String }
                val outputs = (sessionClass.getMethod("getOutputNames").invoke(session) as Set<*>)
                    .map { it as String }
                return ReflectiveOrtModelRunner(
                    envClass = envClass,
                    sessionClass = sessionClass,
                    tensorClass = tensorClass,
                    env = env,
                    session = session,
                    inputNames = inputs,
                    outputNames = outputs,
                )
            } catch (e: InvocationTargetException) {
                throw ModelUnavailableException(
                    "ONNX Runtime could not create a session: ${rootMessage(e)}",
                    e.targetException,
                )
            } catch (e: ReflectiveOperationException) {
                throw ModelUnavailableException(
                    "ONNX Runtime API mismatch: ${e.message}",
                    e,
                )
            } catch (e: LinkageError) {
                throw ModelUnavailableException(
                    "ONNX Runtime native library did not load: ${e.message}",
                    e,
                )
            }
        }

        private fun rootMessage(e: InvocationTargetException): String =
            e.targetException?.message ?: e.message ?: e.toString()

        private fun closeQuietly(value: Any?) {
            if (value is AutoCloseable) {
                try {
                    value.close()
                } catch (_: Exception) {
                    // Best effort: a failed close must not mask the inference result.
                }
            }
        }
    }
}
