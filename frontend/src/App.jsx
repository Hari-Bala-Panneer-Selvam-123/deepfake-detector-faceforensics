import { useState, useCallback } from "react"
import axios from "axios"

const API_URL = "http://localhost:5000"

export default function App() {
  const [image, setImage]         = useState(null)
  const [preview, setPreview]     = useState(null)
  const [result, setResult]       = useState(null)
  const [loading, setLoading]     = useState(false)
  const [error, setError]         = useState(null)
  const [dragging, setDragging]   = useState(false)

  // ── Handle file selection ──────────────────────────────
  const handleFile = useCallback((file) => {
    if (!file) return
    const allowed = ["image/jpeg", "image/png", "image/webp"]
    if (!allowed.includes(file.type)) {
      setError("Please upload a JPG, PNG or WebP image")
      return
    }
    setImage(file)
    setPreview(URL.createObjectURL(file))
    setResult(null)
    setError(null)
  }, [])

  const handleFileInput = (e) => handleFile(e.target.files[0])

  // ── Drag and drop handlers ─────────────────────────────
  const handleDragOver  = (e) => { e.preventDefault(); setDragging(true)  }
  const handleDragLeave = (e) => { e.preventDefault(); setDragging(false) }
  const handleDrop      = (e) => {
    e.preventDefault()
    setDragging(false)
    handleFile(e.dataTransfer.files[0])
  }

  // ── Submit image to Flask API ──────────────────────────
  const handleSubmit = async () => {
    if (!image) return
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const formData = new FormData()
      formData.append("image", image)

      const response = await axios.post(`${API_URL}/predict`, formData, {
        headers: { "Content-Type": "multipart/form-data" }
      })

      setResult(response.data)
    } catch (err) {
      setError(
        err.response?.data?.error ||
        "Could not connect to the API. Make sure Flask is running."
      )
    } finally {
      setLoading(false)
    }
  }

  // ── Reset everything ───────────────────────────────────
  const handleReset = () => {
    setImage(null)
    setPreview(null)
    setResult(null)
    setError(null)
  }

  return (
    <div className="min-h-screen bg-gray-950 text-white">

      {/* ── Header ── */}
      <header className="border-b border-gray-800 px-6 py-4">
        <div className="max-w-4xl mx-auto flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-violet-600 flex items-center justify-center text-sm font-bold">
            D
          </div>
          <div>
            <h1 className="text-lg font-semibold leading-none">
              Deepfake Detector
            </h1>
            <p className="text-xs text-gray-400 mt-0.5">
              EfficientNet-B4 + Grad-CAM Explainability
            </p>
          </div>
        </div>
      </header>

      {/* ── Main content ── */}
      <main className="max-w-4xl mx-auto px-6 py-10">

        {/* ── Upload area ── */}
        {!result && (
          <div className="mb-8">
            <div
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              className={`
                border-2 border-dashed rounded-2xl p-12 text-center
                transition-all duration-200 cursor-pointer
                ${dragging
                  ? "border-violet-500 bg-violet-950/30"
                  : "border-gray-700 hover:border-gray-500 bg-gray-900/50"
                }
              `}
              onClick={() => document.getElementById("fileInput").click()}
            >
              {preview ? (
                <div className="flex flex-col items-center gap-4">
                  <img
                    src={preview}
                    alt="Preview"
                    className="max-h-64 rounded-xl object-contain"
                  />
                  <p className="text-sm text-gray-400">{image?.name}</p>
                </div>
              ) : (
                <div className="flex flex-col items-center gap-3">
                  <div className="w-16 h-16 rounded-full bg-gray-800 flex items-center justify-center text-3xl">
                    🖼️
                  </div>
                  <div>
                    <p className="text-gray-300 font-medium">
                      Drop an image here or click to upload
                    </p>
                    <p className="text-gray-500 text-sm mt-1">
                      JPG, PNG or WebP — face images work best
                    </p>
                  </div>
                </div>
              )}
            </div>

            <input
              id="fileInput"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={handleFileInput}
              className="hidden"
            />

            {/* ── Error message ── */}
            {error && (
              <div className="mt-4 p-4 bg-red-950/50 border border-red-800 rounded-xl text-red-300 text-sm">
                {error}
              </div>
            )}

            {/* ── Analyse button ── */}
            {preview && (
              <button
                onClick={handleSubmit}
                disabled={loading}
                className="
                  mt-4 w-full py-3 rounded-xl font-semibold text-sm
                  bg-violet-600 hover:bg-violet-500
                  disabled:opacity-50 disabled:cursor-not-allowed
                  transition-all duration-200
                "
              >
                {loading ? (
                  <span className="flex items-center justify-center gap-2">
                    <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                    Analysing...
                  </span>
                ) : (
                  "Analyse Image"
                )}
              </button>
            )}
          </div>
        )}

        {/* ── Results ── */}
        {result && (
          <div className="space-y-6">

            {/* ── Verdict banner ── */}
            <div className={`
              rounded-2xl p-6 border
              ${result.is_fake
                ? "bg-red-950/40 border-red-800"
                : "bg-green-950/40 border-green-800"
              }
            `}>
              <div className="flex items-center justify-between">
                <div>
                  <div className="flex items-center gap-3 mb-1">
                    <span className="text-4xl">
                      {result.is_fake ? "⚠️" : "✅"}
                    </span>
                    <span className={`
                      text-3xl font-bold
                      ${result.is_fake ? "text-red-400" : "text-green-400"}
                    `}>
                      {result.label}
                    </span>
                  </div>
                  <p className="text-gray-300 text-sm">
                    {result.is_fake
                      ? "This image shows signs of AI manipulation"
                      : "This image appears to be authentic"
                    }
                  </p>
                </div>
                <div className="text-right">
                  <div className="text-4xl font-bold text-white">
                    {result.confidence.toFixed(1)}%
                  </div>
                  <div className="text-gray-400 text-sm">confidence</div>
                </div>
              </div>

              {/* ── Confidence bar ── */}
              <div className="mt-4">
                <div className="h-2 bg-gray-800 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${
                      result.is_fake ? "bg-red-500" : "bg-green-500"
                    }`}
                    style={{ width: `${result.confidence}%` }}
                  />
                </div>
              </div>
            </div>

            {/* ── Image comparison ── */}
            <div className="grid grid-cols-2 gap-4">
              <div className="bg-gray-900 rounded-2xl p-4 border border-gray-800">
                <p className="text-xs text-gray-400 mb-3 font-medium uppercase tracking-wider">
                  Original
                </p>
                <img
                  src={preview}
                  alt="Original"
                  className="w-full rounded-xl object-contain max-h-64"
                />
              </div>
              <div className="bg-gray-900 rounded-2xl p-4 border border-gray-800">
                <p className="text-xs text-gray-400 mb-3 font-medium uppercase tracking-wider">
                  Grad-CAM Heatmap
                </p>
                <img
                  src={`data:image/jpeg;base64,${result.heatmap_base64}`}
                  alt="Grad-CAM Heatmap"
                  className="w-full rounded-xl object-contain max-h-64"
                />
              </div>
            </div>

            {/* ── Heatmap explanation ── */}
            <div className="bg-gray-900 rounded-2xl p-4 border border-gray-800 text-sm text-gray-400">
              <span className="text-white font-medium">What is the heatmap? </span>
              Red and yellow regions show where the model focused when making
              its decision. High activation near face boundaries, eyes or skin
              texture often indicates deepfake artifacts.
            </div>

            {/* ── Analyse another button ── */}
            <button
              onClick={handleReset}
              className="w-full py-3 rounded-xl font-semibold text-sm border border-gray-700 hover:border-gray-500 hover:bg-gray-900 transition-all duration-200"
            >
              Analyse Another Image
            </button>
          </div>
        )}

      </main>
    </div>
  )
}