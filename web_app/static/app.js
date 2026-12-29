// Client-side logic for the Brain Tumor MRI Detector web app.

const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const uploadPrompt = document.getElementById("uploadPrompt");
const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");
const fileName = document.getElementById("fileName");
const clearBtn = document.getElementById("clearBtn");

const modeButtons = document.querySelectorAll(".mode-btn");
const confGroup = document.getElementById("confGroup");
const confSlider = document.getElementById("confSlider");
const confValue = document.getElementById("confValue");

const analyzeBtn = document.getElementById("analyzeBtn");
const analyzeText = document.getElementById("analyzeText");
const analyzeSpinner = document.getElementById("analyzeSpinner");
const errorBox = document.getElementById("errorBox");

const emptyState = document.getElementById("emptyState");
const resultsContent = document.getElementById("resultsContent");
const overallBanner = document.getElementById("overallBanner");

const xceptionBlock = document.getElementById("xceptionBlock");
const xceptionBadge = document.getElementById("xceptionBadge");
const xceptionLabel = document.getElementById("xceptionLabel");
const xceptionConf = document.getElementById("xceptionConf");
const probBars = document.getElementById("probBars");

const yoloBlock = document.getElementById("yoloBlock");
const yoloBadge = document.getElementById("yoloBadge");
const yoloSummaryText = document.getElementById("yoloSummaryText");
const yoloImage = document.getElementById("yoloImage");
const boxList = document.getElementById("boxList");

let selectedFile = null;
let selectedMode = "both";

// Upload interactions
dropZone.addEventListener("click", (e) => {
  if (e.target === clearBtn) return;
  fileInput.click();
});

dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (file) handleFile(file);
});

clearBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  resetUpload();
});

function handleFile(file) {
  hideError();
  selectedFile = file;
  fileName.textContent = file.name;
  previewImage.src = URL.createObjectURL(file);
  uploadPrompt.classList.add("hidden");
  previewContainer.classList.remove("hidden");
  analyzeBtn.disabled = false;
}

function resetUpload() {
  selectedFile = null;
  fileInput.value = "";
  previewImage.src = "";
  uploadPrompt.classList.remove("hidden");
  previewContainer.classList.add("hidden");
  analyzeBtn.disabled = true;
  resultsContent.classList.add("hidden");
  emptyState.classList.remove("hidden");
  hideError();
}

// Mode selector buttons
modeButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    modeButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedMode = btn.dataset.mode;

    // Show YOLO confidence slider only when YOLO will run
    confGroup.classList.toggle("hidden", selectedMode === "xception");
  });
});

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

// Submit for inference
analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  hideError();
  setLoading(true);

  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("mode", selectedMode);
  formData.append("conf", confSlider.value);

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();

    if (!res.ok) {
      showError(data.error || "Something went wrong while analyzing the image.");
      return;
    }

    renderResults(data);
  } catch (err) {
    showError("Could not reach the server. Make sure app.py is running.");
  } finally {
    setLoading(false);
  }
});

function setLoading(isLoading) {
  analyzeBtn.disabled = isLoading || !selectedFile;
  analyzeSpinner.classList.toggle("hidden", !isLoading);
  analyzeText.textContent = isLoading ? "Analyzing..." : "Analyze MRI";
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function hideError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function renderResults(data) {
  emptyState.classList.add("hidden");
  resultsContent.classList.remove("hidden");

  // Overall summary banner
  overallBanner.className = "overall-banner";
  if (data.xception && data.yolo) {
    if (data.xception.has_tumor && data.yolo.has_tumor) {
      overallBanner.classList.add("tumor");
      overallBanner.textContent = "Result: Both models detected signs of a tumor.";
    } else if (!data.xception.has_tumor && !data.yolo.has_tumor) {
      overallBanner.classList.add("clean");
      overallBanner.textContent = "Result: Neither model detected a tumor.";
    } else {
      overallBanner.classList.add("mixed");
      overallBanner.textContent =
        "Result: Models disagree — compare both outputs below (they were trained on different MRI formats).";
    }
  } else if (data.xception) {
    overallBanner.classList.add(data.xception.has_tumor ? "tumor" : "clean");
    overallBanner.textContent = data.xception.has_tumor
      ? `Result: Tumor detected (${data.xception.predicted_label}, ${data.xception.confidence_percent.toFixed(1)}%).`
      : `Result: No tumor detected (${data.xception.confidence_percent.toFixed(1)}% confidence).`;
  } else if (data.yolo) {
    overallBanner.classList.add(data.yolo.has_tumor ? "tumor" : "clean");
    overallBanner.textContent = data.yolo.has_tumor
      ? `Result: Detected ${data.yolo.num_detections} tumor region(s).`
      : `Result: No tumor bounding box detected above ${data.yolo.confidence_threshold.toFixed(2)}.`;
  }

  // Xception card
  if (data.xception) {
    const x = data.xception;
    xceptionBlock.classList.remove("hidden");
    xceptionBadge.textContent = x.has_tumor ? "Tumor Detected" : "No Tumor";
    xceptionBadge.className = `status-badge ${x.has_tumor ? "tumor" : "clean"}`;
    xceptionLabel.textContent = x.predicted_label;
    xceptionConf.textContent = `${x.confidence_percent.toFixed(2)}% confidence`;

    // Show only the highest-confidence prediction
    probBars.innerHTML = "";
    const top = x.probabilities[0];
    if (top) {
      const row = document.createElement("div");
      row.className = "prob-row";

      const barClass = top.key === "notumor" ? "clean" : "tumor";
      row.innerHTML = `
        <div class="prob-track">
          <div class="prob-fill ${barClass}" style="width: ${Math.max(1, top.percent)}%"></div>
        </div>
      `;
      probBars.appendChild(row);
    }
  } else {
    xceptionBlock.classList.add("hidden");
  }

  // YOLO card
  if (data.yolo) {
    const y = data.yolo;
    yoloBlock.classList.remove("hidden");
    yoloBadge.textContent = y.has_tumor ? `${y.num_detections} Found` : "No Detection";
    yoloBadge.className = `status-badge ${y.has_tumor ? "tumor" : "clean"}`;
    yoloSummaryText.textContent = y.has_tumor
      ? `Highest confidence: ${y.top_confidence_percent.toFixed(2)}% (threshold ${y.confidence_threshold.toFixed(2)})`
      : `No regions above confidence ${y.confidence_threshold.toFixed(2)}. Try lowering the slider if needed.`;
    yoloImage.src = y.annotated_image;

    boxList.innerHTML = "";
    y.boxes.forEach((box, idx) => {
      const div = document.createElement("div");
      div.className = "box-item";
      const [x1, y1, x2, y2] = box.xyxy;
      div.innerHTML = `
        <span><strong>#${idx + 1} ${box.class}</strong> &nbsp;(${x1}, ${y1}) → (${x2}, ${y2})</span>
        <span>${box.confidence_percent.toFixed(2)}%</span>
      `;
      boxList.appendChild(div);
    });
  } else {
    yoloBlock.classList.add("hidden");
  }
}
