const form = document.getElementById("form");
const input = document.getElementById("image");
const preview = document.getElementById("preview");
const button = document.getElementById("submit");
const result = document.getElementById("result");
const maxMb = Number(form.dataset.maxMb);

// textContent, never innerHTML, so nothing shown here can become markup.
function show(message, isError = false) {
  result.textContent = message;
  result.classList.toggle("error", isError);
}

input.addEventListener("change", () => {
  show("");
  URL.revokeObjectURL(preview.src);
  const file = input.files[0];
  preview.hidden = !file;
  if (file) preview.src = URL.createObjectURL(file);
});

preview.addEventListener("error", () => {
  preview.hidden = true;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  // This only saves a wasted upload. The server enforces the real limits.
  if (input.files[0].size > maxMb * 1024 * 1024) {
    show(`That upload is too big. The limit is ${maxMb} MB.`, true);
    return;
  }

  const body = new FormData(form);
  button.disabled = input.disabled = true;
  show("Checking…");
  try {
    const response = await fetch("/classify", { method: "POST", body });
    const data = await response.json();
    if (response.ok) {
      const name = data.label === "dog" ? "Dog" : "Cat";
      show(`${name} (${Math.round(data.confidence * 100)}% confident)`);
    } else {
      show(data.error, true);
    }
  } catch {
    show("Could not reach the server. Try again.", true);
  } finally {
    button.disabled = input.disabled = false;
  }
});
