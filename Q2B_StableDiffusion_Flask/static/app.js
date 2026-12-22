(() => {
    const PRESET_PROMPTS = [
        "A highly realistic photograph of a modern smart factory with industrial robots, automated production lines, detailed machinery, cinematic lighting, 4K quality.",
        "A futuristic electric autonomous rover driving across rocky Martian terrain at golden hour, detailed solar panels and robotic arm, engineering photography, sharp focus.",
        "A serene alpine lake at sunrise surrounded by snow-capped mountain peaks and pine forests, crystal clear water reflection, soft morning mist, landscape photography.",
        "A contemporary sustainable glass and timber university library in daylight, curved cantilevered roof, rooftop gardens, pedestrians walking outside, architectural photography.",
        "A vibrant watercolor and ink illustration of a whimsical floating botanical greenhouse city above the clouds, brass airships, glowing lanterns, intricate storybook style."
    ];

    const catalog = Object.fromEntries((window.MODEL_CATALOG || []).map(m => [m.key, m]));
    const promptInput = document.getElementById("promptInput");
    const negPromptInput = document.getElementById("negPromptInput");
    const modelSelect = document.getElementById("modelSelect");
    const widthInput = document.getElementById("widthInput");
    const heightInput = document.getElementById("heightInput");
    const stepsInput = document.getElementById("stepsInput");
    const guidanceInput = document.getElementById("guidanceInput");
    const seedInput = document.getElementById("seedInput");
    const useModelDefaults = document.getElementById("useModelDefaults");
    const selectedModelInfo = document.getElementById("selectedModelInfo");

    const generateBtn = document.getElementById("generateBtn");
    const compareBtn = document.getElementById("compareBtn");
    const refreshGalleryBtn = document.getElementById("refreshGalleryBtn");

    const errorBanner = document.getElementById("errorBanner");
    const errorText = document.getElementById("errorText");
    const warningBanner = document.getElementById("warningBanner");
    const warningText = document.getElementById("warningText");

    const loadingBar = document.getElementById("loadingBar");
    const loadingMessage = document.getElementById("loadingMessage");
    const loadingTimer = document.getElementById("loadingTimer");

    const resultsSection = document.getElementById("resultsSection");
    const resultsTitle = document.getElementById("resultsTitle");
    const resultsMeta = document.getElementById("resultsMeta");
    const resultsGrid = document.getElementById("resultsGrid");
    const galleryGrid = document.getElementById("galleryGrid");

    let timerHandle = null;

    function esc(s) {
        return String(s ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function showError(msg) {
        errorText.textContent = msg;
        errorBanner.classList.remove("hidden");
    }
    function clearError() {
        errorBanner.classList.add("hidden");
        errorText.textContent = "";
    }
    function showWarnings(list) {
        if (!list || !list.length) {
            warningBanner.classList.add("hidden");
            warningText.textContent = "";
            return;
        }
        warningText.textContent = list.join(" ");
        warningBanner.classList.remove("hidden");
    }

    function setLoading(active, message) {
        generateBtn.disabled = active;
        compareBtn.disabled = active;
        if (active) {
            const start = performance.now();
            loadingMessage.textContent = message || "Working...";
            loadingTimer.textContent = "Elapsed: 0.0 s (first run downloads model weights from Hugging Face)";
            loadingBar.classList.remove("hidden");
            clearInterval(timerHandle);
            timerHandle = setInterval(() => {
                const sec = ((performance.now() - start) / 1000).toFixed(1);
                loadingTimer.textContent = `Elapsed: ${sec} s (first run downloads model weights from Hugging Face)`;
            }, 200);
        } else {
            clearInterval(timerHandle);
            loadingBar.classList.add("hidden");
        }
    }

    function syncSelectedModel() {
        const m = catalog[modelSelect.value];
        if (!m) return;
        widthInput.value = String(m.default_width);
        heightInput.value = String(m.default_height);
        stepsInput.value = String(m.default_steps);
        guidanceInput.value = String(m.default_guidance);
        selectedModelInfo.innerHTML =
            `<strong>${esc(m.repo_id)}</strong> · License: ${esc(m.license)} · ` +
            `Negative prompt: ${m.supports_negative_prompt ? "Yes" : "Ignored (CFG-free)"}<br/>${esc(m.description)}`;
    }

    function renderResultCard(rec) {
        if (rec.status === "error") {
            return `
                <article class="result-card error-card">
                    <h3>${esc(rec.model_name)}</h3>
                    <p class="repo-tag">${esc(rec.repo_id)}</p>
                    <p style="color:#fca5a5;margin:6px 0 0;"><strong>Failed (${esc(rec.error_type || "error")}):</strong> ${esc(rec.error)}</p>
                </article>`;
        }
        const warnHtml = (rec.warnings && rec.warnings.length)
            ? `<p class="card-warn">⚠ ${esc(rec.warnings.join(" "))}</p>`
            : "";
        const vramPill = rec.peak_vram_gb != null ? `<span class="pill">VRAM: ${esc(rec.peak_vram_gb)} GB</span>` : "";
        return `
            <article class="result-card">
                <a href="${esc(rec.image_url)}" target="_blank" rel="noopener">
                    <img src="${esc(rec.image_url)}" alt="${esc(rec.model_name)}" />
                </a>
                <div class="card-body">
                    <h3>${esc(rec.model_name)}</h3>
                    <p class="repo-tag">${esc(rec.repo_id)}</p>
                    <div class="stats-row">
                        <span class="pill">Gen: ${esc(rec.generation_time_s)}s</span>
                        <span class="pill">Load: ${esc(rec.load_time_s)}s${rec.cache_hit ? " (cached)" : ""}</span>
                        <span class="pill">${esc(rec.width)}×${esc(rec.height)}</span>
                        <span class="pill">${esc(rec.steps)} steps</span>
                        <span class="pill">CFG ${esc(rec.guidance_scale)}</span>
                        <span class="pill">Seed ${esc(rec.seed)}</span>
                        ${vramPill}
                    </div>
                    <p class="card-prompt">${esc(rec.prompt)}</p>
                    ${warnHtml}
                </div>
            </article>`;
    }

    async function refreshGallery() {
        try {
            const resp = await fetch("/api/gallery");
            const data = await resp.json();
            const items = (data.items || []).slice(0, 12);
            if (!items.length) {
                galleryGrid.innerHTML = `<p class="muted">No images generated yet.</p>`;
                return;
            }
            galleryGrid.innerHTML = items.map(g => {
                const shortPrompt = (g.prompt || "").length > 90 ? g.prompt.slice(0, 90) + "…" : (g.prompt || "");
                return `
                    <article class="gallery-card">
                        <a href="${esc(g.image_url)}" target="_blank" rel="noopener">
                            <img src="${esc(g.image_url)}" alt="${esc(g.model_name)}" loading="lazy" />
                        </a>
                        <div class="gallery-body">
                            <strong>${esc(g.model_name)}</strong>
                            <span class="muted">${esc(g.generation_time_s)}s · ${esc(g.width)}×${esc(g.height)}${g.steps ? ` · ${esc(g.steps)} steps` : ""} · seed ${esc(g.seed)}</span>
                            <p>${esc(shortPrompt)}</p>
                        </div>
                    </article>`;
            }).join("");
        } catch (err) {
            console.error("Gallery refresh failed", err);
        }
    }

    async function handleGenerate() {
        clearError();
        showWarnings([]);
        const prompt = promptInput.value.trim();
        if (!prompt) {
            showError("Please enter a text prompt before generating.");
            return;
        }
        const payload = {
            prompt,
            negative_prompt: negPromptInput.value.trim(),
            model_key: modelSelect.value,
            width: Number(widthInput.value),
            height: Number(heightInput.value),
            steps: Number(stepsInput.value),
            guidance_scale: Number(guidanceInput.value),
            seed: Number(seedInput.value),
        };
        setLoading(true, `Generating with ${catalog[payload.model_key]?.display_name || payload.model_key}...`);
        try {
            const resp = await fetch("/api/generate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await resp.json();
            if (!resp.ok || !data.ok) {
                showError(data.error || `Request failed (${resp.status}).`);
                return;
            }
            const rec = data.result;
            showWarnings(rec.warnings || []);
            resultsTitle.textContent = "Generated Result";
            resultsMeta.textContent = `Seed ${rec.seed} · ${rec.device.toUpperCase()} · Total ${rec.total_time_s}s`;
            resultsGrid.innerHTML = renderResultCard(rec);
            resultsSection.classList.remove("hidden");
            await refreshGallery();
        } catch (err) {
            showError(`Network error: ${err.message}`);
        } finally {
            setLoading(false);
        }
    }

    async function handleCompare() {
        clearError();
        showWarnings([]);
        const prompt = promptInput.value.trim();
        if (!prompt) {
            showError("Please enter a text prompt before comparing models.");
            return;
        }
        const selected = Array.from(document.querySelectorAll('input[name="compare_models"]:checked')).map(el => el.value);
        if (selected.length < 2) {
            showError("Please select at least 2 models under Compare Mode.");
            return;
        }
        const payload = {
            prompt,
            negative_prompt: negPromptInput.value.trim(),
            model_keys: selected,
            seed: Number(seedInput.value),
        };
        if (!useModelDefaults.checked) {
            payload.width = Number(widthInput.value);
            payload.height = Number(heightInput.value);
            payload.steps = Number(stepsInput.value);
            payload.guidance_scale = Number(guidanceInput.value);
        }
        setLoading(true, `Comparing ${selected.length} models sequentially (prevents VRAM overflow)...`);
        try {
            const resp = await fetch("/api/compare", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await resp.json();
            if (!data.results || !data.results.length) {
                showError(data.error || `Comparison failed (${resp.status}).`);
                return;
            }
            const allWarnings = data.results.flatMap(r => r.warnings || []);
            showWarnings(allWarnings);
            if (!data.ok) {
                showError("All selected models failed. See details inside each card below.");
            }
            resultsTitle.textContent = `Side-by-Side Comparison (${data.results.length} models)`;
            resultsMeta.textContent = `Prompt shared · Seed ${data.seed} · ID ${data.comparison_id}`;
            resultsGrid.innerHTML = data.results.map(renderResultCard).join("");
            resultsSection.classList.remove("hidden");
            await refreshGallery();
        } catch (err) {
            showError(`Network error: ${err.message}`);
        } finally {
            setLoading(false);
        }
    }

    document.querySelectorAll(".chip").forEach(btn => {
        btn.addEventListener("click", () => {
            const idx = Number(btn.dataset.preset);
            promptInput.value = PRESET_PROMPTS[idx] || "";
        });
    });

    modelSelect.addEventListener("change", syncSelectedModel);
    generateBtn.addEventListener("click", handleGenerate);
    compareBtn.addEventListener("click", handleCompare);
    refreshGalleryBtn.addEventListener("click", refreshGallery);

    syncSelectedModel();
})();
