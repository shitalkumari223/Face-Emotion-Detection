// ===============================
// GET HTML ELEMENTS
// ===============================

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");

const startCamera = document.getElementById("startCamera");
const captureBtn = document.getElementById("captureBtn");
const stopCamera = document.getElementById("stopCamera");

const imageInput = document.getElementById("imageInput");
const uploadBtn = document.getElementById("uploadBtn");

const preview = document.getElementById("preview");

const errorMessage = document.getElementById("errorMessage");
const resultSection = document.getElementById("resultSection");
const faceResults = document.getElementById("faceResults");


// ===============================
// GLOBAL VARIABLES
// ===============================

let cameraStream = null;
let selectedFile = null;


// ===============================
// SHOW ERROR MESSAGE
// ===============================

function showError(message) {

    errorMessage.textContent = message;

}


// ===============================
// CAMERA START
// ===============================

startCamera.addEventListener("click", async function () {

    try {

        errorMessage.textContent = "";

        if (!navigator.mediaDevices ||
            !navigator.mediaDevices.getUserMedia) {

            throw new Error("Camera is not supported by this browser.");

        }

        cameraStream = await navigator.mediaDevices.getUserMedia({

            video: {
                facingMode: "user"
            },

            audio: false

        });

        video.srcObject = cameraStream;

        await video.play();

        showError("Camera started successfully.");

    }

    catch (error) {

        console.error("Camera Error:", error);

        showError(
            "Camera access nahi mila. Permission check karo."
        );

    }

});


// ===============================
// CAMERA STOP
// ===============================

stopCamera.addEventListener("click", function () {

    if (cameraStream) {

        cameraStream.getTracks().forEach(function (track) {

            track.stop();

        });

        cameraStream = null;

        video.srcObject = null;

        showError("Camera stopped.");

    }

});


// ===============================
// CAMERA IMAGE CAPTURE
// ===============================

captureBtn.addEventListener("click", async function () {

    if (!cameraStream) {

        showError("Pehle camera start karo.");

        return;

    }

    if (!video.videoWidth) {

        showError("Camera abhi ready nahi hai.");

        return;

    }

    canvas.width = video.videoWidth;

    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    context.drawImage(

        video,

        0,

        0,

        canvas.width,

        canvas.height

    );

    canvas.toBlob(async function (blob) {

        if (!blob) {

            showError("Image capture failed.");

            return;

        }

        const file = new File(

            [blob],

            "camera-image.jpg",

            {
                type: "image/jpeg"
            }

        );

        await sendImage(file);

    }, "image/jpeg");

});


// ===============================
// GALLERY IMAGE SELECTION
// ===============================

imageInput.addEventListener("change", function () {

    const file = imageInput.files[0];

    selectedFile = null;

    resultSection.hidden = true;

    faceResults.replaceChildren();

    errorMessage.textContent = "";

    if (!file) {

        preview.style.display = "none";

        return;

    }

    const allowedTypes = [

        "image/jpeg",

        "image/png"

    ];

    if (!allowedTypes.includes(file.type)) {

        showError("Sirf JPG aur PNG images allowed hain.");

        imageInput.value = "";

        preview.style.display = "none";

        return;

    }

    if (file.size > 10 * 1024 * 1024) {

        showError("Image size 10 MB se kam honi chahiye.");

        imageInput.value = "";

        preview.style.display = "none";

        return;

    }

    selectedFile = file;

    preview.src = URL.createObjectURL(file);

    preview.style.display = "block";

});


// ===============================
// GALLERY UPLOAD BUTTON
// ===============================

uploadBtn.addEventListener("click", async function () {

    if (!selectedFile) {

        showError("Pehle gallery se image select karo.");

        return;

    }

    await sendImage(selectedFile);

});


// ===============================
// SEND IMAGE TO FLASK
// ===============================

async function sendImage(file) {

    errorMessage.textContent = "";

    resultSection.hidden = true;

    faceResults.replaceChildren();

    const formData = new FormData();

    formData.append("image", file);

    captureBtn.disabled = true;

    uploadBtn.disabled = true;

    try {

        showError("Detecting emotions... Please wait.");

        console.log("Sending image to Flask...");

        const response = await fetch("/predict", {

            method: "POST",

            body: formData

        });

        console.log("Response Status:", response.status);

        const data = await response.json();

        console.log("Backend Response:", data);

        if (!response.ok) {

            throw new Error(

                data.error || "Prediction failed."

            );

        }

        showResults(data);

    }

    catch (error) {

        console.error("Prediction Error:", error);

        if (error instanceof TypeError) {

            showError(
                "Flask server se connection nahi ho raha. Server check karo."
            );

        }

        else {

            showError(error.message);

        }

    }

    finally {

        captureBtn.disabled = false;

        uploadBtn.disabled = false;

    }

}


// ===============================
// DISPLAY PREDICTION RESULTS
// ===============================

function showResults(data) {

    faceResults.replaceChildren();

    if (!data.faces || data.faces.length === 0) {

        showError("No face detected in this image.");

        return;

    }

    data.faces.forEach(function (face, index) {

        const card = document.createElement("div");

        card.className = "face-card";


        // Face heading

        const heading = document.createElement("h3");

        heading.textContent =

            "Face " + (index + 1) + " : " + face.emotion;


        // Confidence

        const confidence = document.createElement("p");

        confidence.textContent =

            "Confidence: " + face.confidence + "%";


        card.appendChild(heading);

        card.appendChild(confidence);


        // Emotion probabilities

        if (face.probabilities) {

            Object.entries(face.probabilities).forEach(

                function ([emotion, score]) {

                    const row = document.createElement("div");

                    row.className = "probability-row";


                    const label = document.createElement("div");

                    label.className = "probability-label";


                    const name = document.createElement("span");

                    name.textContent = emotion;


                    const percentage = document.createElement("span");

                    percentage.textContent = score + "%";


                    label.appendChild(name);

                    label.appendChild(percentage);


                    // Progress bar

                    const bar = document.createElement("div");

                    bar.className = "bar";


                    const fill = document.createElement("div");

                    fill.className = "bar-fill";


                    fill.style.width =

                        Math.min(100, Math.max(0, Number(score) || 0))
                        + "%";


                    bar.appendChild(fill);


                    row.appendChild(label);

                    row.appendChild(bar);


                    card.appendChild(row);

                }

            );

        }

        faceResults.appendChild(card);

    });


    resultSection.hidden = false;

    errorMessage.textContent = "";

}


// ===============================
// PAGE CLEANUP
// ===============================

window.addEventListener("beforeunload", function () {

    if (cameraStream) {

        cameraStream.getTracks().forEach(function (track) {

            track.stop();

        });

    }

});