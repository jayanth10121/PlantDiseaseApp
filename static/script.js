let selectedFile = null;

const dropArea = document.getElementById("dropArea");
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const resultBox = document.getElementById("resultBox");
const resultText = document.getElementById("resultText");
const confidenceFill = document.getElementById("confidenceFill");
const loader = document.getElementById("loader");

// CLICK TO OPEN FILE PICKER
dropArea.addEventListener("click", () => fileInput.click());

// DRAG AND DROP
dropArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropArea.style.background = "rgba(255,255,255,0.8)";
});

dropArea.addEventListener("dragleave", () => {
    dropArea.style.background = "rgba(255,255,255,0.35)";
});

dropArea.addEventListener("drop", (e) => {
    e.preventDefault();
    selectedFile = e.dataTransfer.files[0];
    fileInput.files = e.dataTransfer.files;
    showPreview(selectedFile);

    dropArea.style.background = "rgba(255,255,255,0.35)";
});

// FILE INPUT PREVIEW
fileInput.addEventListener("change", (e) => {
    selectedFile = e.target.files[0];
    showPreview(selectedFile);
});

// SHOW IMAGE PREVIEW
function showPreview(file) {
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (img) => {
        preview.src = img.target.result;
        preview.style.display = "block";
    };
    reader.readAsDataURL(file);
}

// PREDICT FUNCTION
function predictImage() {
    if (!selectedFile) {
        alert("Please upload an image first!");
        return;
    }

    loader.style.display = "block";
    resultBox.style.display = "none";

    let formData = new FormData();
    formData.append("image", selectedFile);

    fetch("/predict", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        loader.style.display = "none";
        resultBox.style.display = "block";

        resultText.innerHTML = `Prediction: <b>${data.label}</b>`;

        let confidence = data.confidence * 100;
        confidenceFill.style.width = confidence + "%";
    })
    .catch(err => {
        loader.style.display = "none";
        console.error(err);
    });
}
