document.addEventListener("DOMContentLoaded", () => {
  const themeToggle = document.getElementById("themeToggle");
  const savedTheme = localStorage.getItem("srms-theme");
  if (savedTheme === "dark") {
    document.body.classList.add("dark");
  }
  if (themeToggle) {
    themeToggle.textContent = document.body.classList.contains("dark")
      ? "Light Mode"
      : "Dark Mode";
    themeToggle.addEventListener("click", () => {
      document.body.classList.toggle("dark");
      const dark = document.body.classList.contains("dark");
      localStorage.setItem("srms-theme", dark ? "dark" : "light");
      themeToggle.textContent = dark ? "Light Mode" : "Dark Mode";
    });
  }

  document.querySelectorAll(".card").forEach((card, idx) => {
    card.classList.add("reveal");
    card.style.animationDelay = `${Math.min(idx * 0.04, 0.2)}s`;
  });

  const searchInputs = document.querySelectorAll(".table-search");
  searchInputs.forEach((input) => {
    const targetId = input.getAttribute("data-table-target");
    const table = document.getElementById(targetId);
    if (!table) return;
    const tbody = table.querySelector("tbody");
    if (!tbody) return;

    input.addEventListener("input", () => {
      const query = input.value.trim().toLowerCase();
      const rows = Array.from(tbody.querySelectorAll("tr"));
      let visibleCount = 0;
      rows.forEach((row) => {
        const text = row.innerText.toLowerCase();
        const match = text.includes(query);
        row.style.display = match ? "" : "none";
        if (match) visibleCount += 1;
      });

      let empty = tbody.querySelector(".dynamic-empty-row");
      if (visibleCount === 0) {
        if (!empty) {
          empty = document.createElement("tr");
          empty.className = "dynamic-empty-row";
          const td = document.createElement("td");
          td.colSpan = table.querySelectorAll("thead th").length || 1;
          td.textContent = "No matching records found.";
          empty.appendChild(td);
          tbody.appendChild(empty);
        }
      } else if (empty) {
        empty.remove();
      }
    });
  });

  const startCamera = document.getElementById("startCamera");
  const captureFace = document.getElementById("captureFace");
  const video = document.getElementById("cameraPreview");
  const canvas = document.getElementById("cameraCanvas");
  const faceStatus = document.getElementById("faceStatus");
  const faceStudent = document.getElementById("faceStudent");
  let cameraStream = null;

  if (startCamera && captureFace && video && canvas) {
    startCamera.addEventListener("click", async () => {
      try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        video.srcObject = cameraStream;
        faceStatus.textContent = "Camera ready.";
      } catch (error) {
        faceStatus.textContent = "Unable to start camera. Allow webcam permission and try again.";
      }
    });

    captureFace.addEventListener("click", async () => {
      if (!faceStudent.value) {
        faceStatus.textContent = "Select a student before marking attendance.";
        return;
      }
      if (!cameraStream) {
        faceStatus.textContent = "Start the camera first.";
        return;
      }
      const width = video.videoWidth || 640;
      const height = video.videoHeight || 480;
      canvas.width = width;
      canvas.height = height;
      canvas.getContext("2d").drawImage(video, 0, 0, width, height);
      const image = canvas.toDataURL("image/jpeg", 0.9);
      faceStatus.textContent = "Detecting face...";

      try {
        const response = await fetch("/face-attendance/detect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ student_id: faceStudent.value, image }),
        });
        const data = await response.json();
        faceStatus.textContent = data.message || "Detection complete.";
      } catch (error) {
        faceStatus.textContent = "Face detection request failed.";
      }
    });
  }
});
