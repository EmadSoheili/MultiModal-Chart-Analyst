const chatBox = document.getElementById("chatBox");
const passkeyInput = document.getElementById("passkeyInput");
const analyzeForm = document.getElementById("analyzeForm");
const fileInput = document.getElementById("fileInput");
const clearFilesBtn = document.getElementById("clearFilesBtn");
const selectedFilesListEl = document.getElementById("selectedFilesList");
const selectedFilesCountEl = document.getElementById("selectedFilesCount");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const threadInfo = document.getElementById("threadInfo");

const statusBadge = document.getElementById("statusBadge");
const statusText = document.getElementById("statusText");

const hitlPanel = document.getElementById("hitlPanel");
const hitlReason = document.getElementById("hitlReason");
const hitlFeedback = document.getElementById("hitlFeedback");
const approveBtn = document.getElementById("approveBtn");

let currentThreadId = null;
let selectedFiles = [];

const savedPasskey = sessionStorage.getItem("demo_passkey");
if (savedPasskey) {
  passkeyInput.value = savedPasskey;
}
passkeyInput.addEventListener("input", () => {
  sessionStorage.setItem("demo_passkey", passkeyInput.value);
});

function getPasskey() {
  return passkeyInput.value.trim();
}

function setStatus(color, label) {
  statusBadge.className = `status-badge status-${color}`;
  statusText.textContent = label;
}

function renderSelectedFiles() {
  selectedFilesListEl.innerHTML = "";

  if (selectedFiles.length === 0) {
    selectedFilesCountEl.textContent = "No files selected yet.";
    return;
  }

  selectedFilesCountEl.textContent = `${selectedFiles.length} file(s) ready to upload.`;

  selectedFiles.forEach((file, idx) => {
    const chip = document.createElement("span");
    chip.className = "file-chip";

    const nameSpan = document.createElement("span");
    nameSpan.textContent = file.name;

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.title = `Remove ${file.name}`;
    removeBtn.textContent = "x";
    removeBtn.addEventListener("click", () => {
      selectedFiles.splice(idx, 1);
      renderSelectedFiles();
    });

    chip.appendChild(nameSpan);
    chip.appendChild(removeBtn);
    selectedFilesListEl.appendChild(chip);
  });
}

fileInput.addEventListener("change", () => {
  for (const f of Array.from(fileInput.files || [])) {
    const duplicate = selectedFiles.some(
      (existing) => existing.name === f.name && existing.size === f.size
    );
    if (!duplicate) {
      selectedFiles.push(f);
    }
  }
  fileInput.value = "";
  renderSelectedFiles();
});

clearFilesBtn.addEventListener("click", () => {
  selectedFiles = [];
  fileInput.value = "";
  renderSelectedFiles();
});

function appendMessage(text, type = "bot-msg") {
  const div = document.createElement("div");
  div.className = `msg ${type}`;
  div.textContent = text;
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
  return div;
}

function buildReportParagraphs(summary) {
  const paragraphs = [];

  const headline = (summary.headline || "").trim();
  const takeaways = (summary.key_takeaways || []).filter(Boolean);
  const firstPara = [headline ? `${headline}.` : "", ...takeaways]
    .filter(Boolean)
    .join(" ");
  if (firstPara) paragraphs.push(firstPara);

  const risks = (summary.risks_and_anomalies || []).filter(Boolean);
  if (risks.length > 0) {
    paragraphs.push(`Key Risks & Unclear Numbers: ${risks.join(" ")}`);
  }

  const actions = (summary.recommended_actions || []).filter(Boolean);
  if (actions.length > 0) {
    paragraphs.push(`Recommended Next Steps: ${actions.join(" ")}`);
  }

  return paragraphs.slice(0, 3).join("\n\n");
}

function formatPayload(data) {
  if (!data || typeof data === "string") return data || "";

  const summary =
    data.executive_summary ||
    (data.synthesize_summary && data.synthesize_summary.executive_summary);

  if (summary) {
    return buildReportParagraphs(summary);
  }

  if (data.extract_image && Array.isArray(data.extract_image.extractions)) {
    const names = data.extract_image.extractions
      .map((item) => item.filename || "image")
      .join(", ");
    return `Extracted metrics from ${names}.`;
  }

  if (data.analyze_extractions && data.analyze_extractions.analyst_output) {
    return "Completed cross-image comparison and anomaly checks.";
  }

  return "";
}

analyzeForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const passkey = getPasskey();
  const question = questionInput.value.trim();

  if (!passkey) {
    setStatus("red", "Passkey Required");
    appendMessage("Please enter the demo passkey at the top first.", "err-msg");
    passkeyInput.focus();
    return;
  }

  if (selectedFiles.length === 0 || !question) {
    setStatus("red", "Missing Input");
    appendMessage("Please select at least one image and enter a question.", "err-msg");
    return;
  }

  hitlPanel.classList.remove("active");
  sendBtn.disabled = true;
  setStatus("yellow", "Working...");

  const fileNames = selectedFiles.map((f) => f.name).join(", ");
  appendMessage(`Question: ${question}\nFiles: ${fileNames}`, "user-msg");
  const statusEl = appendMessage("Starting analysis...", "bot-msg");

  const formData = new FormData();
  formData.append("user_question", question);
  for (const file of selectedFiles) {
    formData.append("files", file);
  }

  try {
    const response = await fetch("/analyze/stream", {
      method: "POST",
      headers: {
        "X-Passkey": passkey,
      },
      body: formData,
    });

    if (!response.ok) {
      const errText = await response.text();
      setStatus("red", response.status === 401 ? "Invalid Passkey" : "Error");
      statusEl.textContent = `Request failed (${response.status}): ${errText}`;
      statusEl.className = "msg err-msg";
      sendBtn.disabled = false;
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const payload = JSON.parse(part.slice(6));
        if (payload.thread_id) {
          currentThreadId = payload.thread_id;
          threadInfo.textContent = `Thread ID: ${currentThreadId}`;
        }

        if (payload.type === "status") {
          setStatus("yellow", "Working...");
          statusEl.textContent = payload.message;
        } else if (payload.type === "update") {
          setStatus("yellow", "Working...");
          const formatted = formatPayload(payload.data);
          if (formatted) {
            if (payload.data && payload.data.synthesize_summary) {
              appendMessage(formatted, "bot-msg");
            } else {
              statusEl.textContent = formatted;
            }
          }
        } else if (payload.type === "interrupt") {
          setStatus("red", "Waiting for Human Review");
          statusEl.textContent = "Workflow paused for human review.";
          const reason =
            (payload.interrupt && payload.interrupt.reason) ||
            "Human review requested before finalizing the report.";
          hitlReason.textContent = reason;
          hitlPanel.classList.add("active");
        } else if (payload.type === "error") {
          setStatus("red", "Error");
          statusEl.textContent = `Error: ${payload.message}`;
          statusEl.className = "msg err-msg";
        } else if (payload.type === "done") {
          setStatus("green", "Done");
          statusEl.textContent = "Analysis complete.";
        }
      }
    }
  } catch (err) {
    setStatus("red", "Network Error");
    statusEl.textContent = `Network error: ${err.message}`;
    statusEl.className = "msg err-msg";
  } finally {
    sendBtn.disabled = false;
  }
});

approveBtn.addEventListener("click", async () => {
  if (!currentThreadId) return;
  const passkey = getPasskey();
  if (!passkey) {
    setStatus("red", "Passkey Required");
    appendMessage("Please enter the demo passkey at the top first.", "err-msg");
    passkeyInput.focus();
    return;
  }

  approveBtn.disabled = true;
  setStatus("yellow", "Resuming...");
  const feedback = hitlFeedback.value.trim();

  try {
    const res = await fetch("/analyze/resume", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Passkey": passkey,
      },
      body: JSON.stringify({
        thread_id: currentThreadId,
        decision: "approve",
        feedback: feedback || null,
      }),
    });

    if (!res.ok) {
      const errText = await res.text();
      setStatus("red", res.status === 401 ? "Invalid Passkey" : "Resume Error");
      appendMessage(`Resume failed (${res.status}): ${errText}`, "err-msg");
      return;
    }

    const data = await res.json();
    hitlPanel.classList.remove("active");
    hitlFeedback.value = "";
    setStatus("green", "Done");
    const report = formatPayload(data.result || data);
    appendMessage(report || "Analysis completed.", "bot-msg");
  } catch (err) {
    setStatus("red", "Network Error");
    appendMessage(`Resume failed: ${err.message}`, "err-msg");
  } finally {
    approveBtn.disabled = false;
  }
});

setStatus("green", "Ready");
renderSelectedFiles();