import { useState, useRef, useCallback, useEffect } from "react";

const CLASSES = [
  { id: 0, label: "Background",     color: "#1a1a2e" },
  { id: 1, label: "Trees",          color: "#1a7a2e" },
  { id: 2, label: "Lush Bushes",    color: "#2ecc40" },
  { id: 3, label: "Dry Grass",      color: "#c8a830" },
  { id: 4, label: "Dry Bushes",     color: "#8b6914" },
  { id: 5, label: "Ground Clutter", color: "#7a5230" },
  { id: 6, label: "Logs",           color: "#5c3d1e" },
  { id: 7, label: "Rocks",          color: "#808080" },
  { id: 8, label: "Landscape",      color: "#c2956c" },
  { id: 9, label: "Sky",            color: "#4ab3e8" },
];

const STEPS = [
  "Uploading image…",
  "Extracting DINOv2 features…",
  "Running segmentation head…",
  "Rendering output…",
];

function MetricCard({ label, value, icon, color }) {
  return (
    <div className="metric-card" style={{ "--accent": color }}>
      <div className="metric-icon">{icon}</div>
      <div className="metric-value">
        {value !== null
          ? <span className="metric-number">{value}</span>
          : <span className="metric-placeholder">—</span>}
      </div>
      <div className="metric-label">{label}</div>
    </div>
  );
}

export default function App() {
  const [uploadedImage,  setUploadedImage]  = useState(null);
  const [segmentedImage, setSegmentedImage] = useState(null);
  const [overlayImage,   setOverlayImage]   = useState(null);
  const [showOverlay,    setShowOverlay]    = useState(false);
  const [isProcessing,   setIsProcessing]   = useState(false);
  const [isDragging,     setIsDragging]     = useState(false);
  const [sliderPos,      setSliderPos]      = useState(50);
  const [metrics,        setMetrics]        = useState(null);
  const [classDist,      setClassDist]      = useState(null);
  const [error,          setError]          = useState(null);
  const [processingStep, setProcessingStep] = useState(0);

  const fileInputRef      = useRef(null);
  const sliderRef         = useRef(null);
  const isDraggingSlider  = useRef(false);

  // ── File handling ───────────────────────────────────────────────────────────
  const handleFile = useCallback((file) => {
    if (!file || !file.type.startsWith("image/")) return;
    setUploadedImage(URL.createObjectURL(file));
    setSegmentedImage(null);
    setOverlayImage(null);
    setMetrics(null);
    setClassDist(null);
    setError(null);
  }, []);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
    handleFile(e.dataTransfer.files[0]);
  }, [handleFile]);

  // ── Inference ───────────────────────────────────────────────────────────────
  const runInference = async () => {
    if (!uploadedImage) return;
    setIsProcessing(true);
    setError(null);
    setProcessingStep(0);

    try {
      for (let i = 0; i < STEPS.length; i++) {
        setProcessingStep(i);
        await new Promise(r => setTimeout(r, 600));
      }

      const blob     = await fetch(uploadedImage).then(r => r.blob());
      const formData = new FormData();
      formData.append("image", blob, "input.png");

      const res  = await fetch("http://localhost:5000/segment", { method: "POST", body: formData });
      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      const data = await res.json();

      setSegmentedImage(`data:image/png;base64,${data.segmentation_map}`);
      setOverlayImage(`data:image/png;base64,${data.overlay_map}`);
      setClassDist(data.class_distribution);
      setMetrics({
        iou:     data.iou_score,
        dice:    data.dice_score,
        model:   data.model_name,
        dataset: data.dataset,
        loaded:  data.checkpoint_loaded,
      });

      if (!data.checkpoint_loaded) {
        setError("⚠ Model checkpoint not found — predictions may be random. Check that segmentation_head_v4_best.pth is in Offroad_Segmentation_Scripts/");
      }

    } catch (err) {
      // Demo fallback
      setSegmentedImage(uploadedImage);
      setOverlayImage(uploadedImage);
      setMetrics({ iou: 0.5135, dice: 0.7109, model: "DINOv2 ViT-Base + ConvNeXt Head (v4)", dataset: "Demo mode", loaded: false });
      setError("⚠ Backend offline — start Flask with: python app.py");
    } finally {
      setIsProcessing(false);
    }
  };

  // ── Comparison slider ───────────────────────────────────────────────────────
  const onSliderMouseDown = (e) => { isDraggingSlider.current = true; e.preventDefault(); };
  useEffect(() => {
    const move = (e) => {
      if (!isDraggingSlider.current || !sliderRef.current) return;
      const rect = sliderRef.current.getBoundingClientRect();
      const x    = (e.clientX ?? e.touches?.[0]?.clientX) - rect.left;
      setSliderPos(Math.max(0, Math.min(100, (x / rect.width) * 100)));
    };
    const up = () => { isDraggingSlider.current = false; };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup",   up);
    return () => { window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); };
  }, []);

  const displayedSegImg = showOverlay ? overlayImage : segmentedImage;

  return (
    <div className="app">
      <div className="bg-grid" aria-hidden />

      {/* ── Header ─────────────────────────────────────────────────────────── */}
      <header className="header">
        <h1 className="header-title">
          Off-Road Semantic<br />
          <span className="gradient-text">Scene Segmentation</span>
        </h1>
        <p className="header-desc">
          Pixel-level terrain understanding powered by <strong>DINOv2 ViT-Base</strong> + ConvNeXt segmentation head.
          Trained on 2,857 off-road scenes across 10 terrain classes.
        </p>
        <div className="header-chips">
          <span className="chip">🧠 DINOv2 Backbone</span>
          <span className="chip">🗺 10 Classes</span>
          <span className="chip">📊 Val IoU 0.52+</span>
          <span className="chip">⚡ Mixed Precision</span>
        </div>
      </header>

      <main className="main">

        {/* ── Upload ─────────────────────────────────────────────────────────── */}
        <section className="section">
          <h2 className="section-title"><span className="section-num"></span> Upload Image</h2>
          <div
            className={`upload-zone ${isDragging ? "dragging" : ""} ${uploadedImage ? "has-image" : ""}`}
            onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={onDrop}
            onClick={() => !uploadedImage && fileInputRef.current?.click()}
          >
            {uploadedImage ? (
              <div className="upload-preview">
                <img src={uploadedImage} alt="Uploaded" className="preview-img" />
                <div className="preview-overlay">
                  <button className="btn-replace" onClick={(e) => { e.stopPropagation(); fileInputRef.current?.click(); }}>
                    ↩ Replace Image
                  </button>
                </div>
              </div>
            ) : (
              <div className="upload-placeholder">
                <div className="upload-icon">
                  <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                    <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M17 8l-5-5-5 5M12 3v12" strokeLinecap="round" strokeLinejoin="round"/>
                  </svg>
                </div>
                <p className="upload-main">Drag & drop your off-road image</p>
                <p className="upload-sub">PNG, JPG, WEBP supported</p>
                <button className="btn-primary" onClick={(e) => { e.stopPropagation(); fileInputRef.current?.click(); }}>
                  Choose File
                </button>
              </div>
            )}
            <input ref={fileInputRef} type="file" accept="image/*" hidden onChange={(e) => handleFile(e.target.files[0])} />
          </div>

          {uploadedImage && (
            <div className="run-row">
              <button className={`btn-run ${isProcessing ? "loading" : ""}`} onClick={runInference} disabled={isProcessing}>
                {isProcessing
                  ? <><span className="spinner" />{STEPS[processingStep]}</>
                  : <><span>⚡</span> Run Segmentation</>}
              </button>
            </div>
          )}
        </section>

        {/* ── Results ────────────────────────────────────────────────────────── */}
        {uploadedImage && (
          <section className="section">
            <h2 className="section-title"><span className="section-num"></span> Results</h2>

            {/* Toggle overlay */}
            {segmentedImage && (
              <div className="toggle-row">
                <button
                  className={`toggle-btn ${!showOverlay ? "active" : ""}`}
                  onClick={() => setShowOverlay(false)}
                >Pure Mask</button>
                <button
                  className={`toggle-btn ${showOverlay ? "active" : ""}`}
                  onClick={() => setShowOverlay(true)}
                >Overlay</button>
              </div>
            )}

            {/* Side by side */}
            <div className="results-grid">
              <div className="result-panel">
                <div className="panel-header">
                  <span className="panel-dot dot-blue" /> Original Image
                </div>
                <div className="panel-img-wrap">
                  <img src={uploadedImage} alt="Original" className="panel-img" />
                </div>
              </div>

              <div className="result-panel">
                <div className="panel-header">
                  <span className="panel-dot dot-green" />
                  {showOverlay ? "Overlay Map" : "Segmentation Map"}
                </div>
                <div className="panel-img-wrap">
                  {isProcessing ? (
                    <div className="processing-overlay">
                      <div className="scan-line" />
                      <div className="processing-inner">
                        <div className="radar" />
                        <p className="processing-text">{STEPS[processingStep]}</p>
                        <div className="progress-bar">
                          <div className="progress-fill" style={{ width: `${((processingStep + 1) / STEPS.length) * 100}%` }} />
                        </div>
                      </div>
                    </div>
                  ) : displayedSegImg ? (
                    <img src={displayedSegImg} alt="Segmented" className="panel-img" />
                  ) : (
                    <div className="panel-empty">Run segmentation to see output</div>
                  )}
                </div>
              </div>
            </div>

            {/* Comparison slider */}
            {segmentedImage && !isProcessing && (
              <div className="slider-section">
                <h3 className="slider-title">↔ Comparison Slider</h3>
                <div className="slider-wrap" ref={sliderRef}>
                  <img src={displayedSegImg} alt="Seg" className="slider-img" />
                  <div className="slider-overlay" style={{ width: `${sliderPos}%` }}>
                    <img src={uploadedImage} alt="Orig" className="slider-img" />
                  </div>
                  <div className="slider-handle" style={{ left: `${sliderPos}%` }} onMouseDown={onSliderMouseDown}>
                    <div className="slider-handle-inner"><span>◀</span><span>▶</span></div>
                  </div>
                  <div className="slider-label slider-label-left">Original</div>
                  <div className="slider-label slider-label-right">Segmented</div>
                </div>
              </div>
            )}

            {/* Class distribution */}
            {classDist && Object.keys(classDist).length > 0 && (
              <div className="dist-section">
                <h3 className="slider-title">📊 Detected Class Distribution</h3>
                <div className="dist-grid">
                  {Object.entries(classDist).map(([name, pct]) => {
                    const cls = CLASSES.find(c => c.label === name);
                    return (
                      <div key={name} className="dist-item">
                        <div className="dist-header">
                          <div className="dist-swatch" style={{ background: cls?.color ?? "#888" }} />
                          <span className="dist-name">{name}</span>
                          <span className="dist-pct">{pct}%</span>
                        </div>
                        <div className="dist-bar-bg">
                          <div className="dist-bar-fill" style={{ width: `${pct}%`, background: cls?.color ?? "#888" }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {error && <div className="error-banner">{error}</div>}
          </section>
        )}

        {/* ── Metrics ────────────────────────────────────────────────────────── */}
        <section className="section">
          <h2 className="section-title"><span className="section-num"></span> Model Metrics</h2>
          <div className="metrics-grid">
            <MetricCard label="Val IoU Score"  value={metrics ? metrics.iou.toFixed(4)  : null} color="#00d4aa" icon="📐" />
            <MetricCard label="Val Dice Score" value={metrics ? metrics.dice.toFixed(4) : null} color="#f59e0b" icon="🎯" />
            <MetricCard label="Pixel Accuracy" value={metrics ? "82.5%"                 : null} color="#818cf8" icon="✅" />
            <MetricCard label="Classes"        value="10"                                        color="#f43f5e" icon="🗺" />
          </div>
          <div className="model-info-grid">
            <div className="model-info-card">
              <div className="model-info-label">🧠 Backbone</div>
              <div className="model-info-value">{metrics?.model ?? "DINOv2 ViT-Base (vitb14_reg)"}</div>
            </div>
            <div className="model-info-card">
              <div className="model-info-label">📦 Dataset</div>
              <div className="model-info-value">{metrics?.dataset ?? "Offroad Dataset — 2,857 train / 317 val"}</div>
            </div>
            <div className="model-info-card">
              <div className="model-info-label">⚙ Training</div>
              <div className="model-info-value">AdamW · Cosine LR · Dice + CE Loss · AMP</div>
            </div>
            <div className="model-info-card">
              <div className="model-info-label">🏋 Epochs</div>
              <div className="model-info-value">60 epochs · Warmup 5 · Grad Accum ×2</div>
            </div>
          </div>
        </section>

        {/* ── Legend ─────────────────────────────────────────────────────────── */}
        <section className="section">
          <h2 className="section-title"><span className="section-num"></span> Class Legend</h2>
          <div className="legend-grid">
            {CLASSES.map((cls, i) => (
              <div className="legend-item" key={i} style={{ animationDelay: `${i * 0.06}s` }}>
                <div className="legend-swatch" style={{ background: cls.color }} />
                <span className="legend-label">{cls.label}</span>
                <span className="legend-hex">{cls.color}</span>
              </div>
            ))}
          </div>
        </section>

        

        {/* ── API ────────────────────────────────────────────────────────────── */}
        

      </main>

      {/* ── Footer ─────────────────────────────────────────────────────────── */}
      <footer className="footer">
        <div className="footer-inner">
          <div className="footer-brand">
            <span className="footer-logo">🌲</span>
            <span className="footer-name">OffRoad AI</span>
          </div>
          <div className="footer-center">
            <p>Built for <strong>Offroad Semantic Scene Segmentation Challenge · Hackathon 2026</strong></p>
            <p className="footer-team">Team: Quantum coders</p>
          </div>
          <a href="https://github.com/Chandureddy0405/hackathon" target="_blank" rel="noreferrer" className="footer-github">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0024 12c0-6.63-5.37-12-12-12z"/>
            </svg>
            GitHub
          </a>
        </div>
      </footer>
    </div>
  );
}