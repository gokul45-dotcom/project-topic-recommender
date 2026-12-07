/**
 * script.js
 * Interactive client-side enhancements for AI Project Topic Recommender
 * (Data Alcott Systems - Task AI-SS-003)
 */

document.addEventListener("DOMContentLoaded", () => {
    // 1. Mobile navigation toggle
    const navToggle = document.getElementById("navToggle");
    const navLinks = document.getElementById("navLinks");
    if (navToggle && navLinks) {
        navToggle.addEventListener("click", () => {
            navLinks.classList.toggle("open");
        });
    }

    // 2. Clickable skill/interest suggestion chips on the Student Profile form
    document.querySelectorAll(".skill-chip-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const targetId = btn.getAttribute("data-target");
            const value = btn.getAttribute("data-value");
            const input = document.getElementById(targetId);
            if (!input || !value) return;

            const current = input.value
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean);

            const exists = current.some(
                (item) => item.toLowerCase() === value.toLowerCase()
            );
            if (!exists) {
                current.push(value);
                input.value = current.join(", ");
            }
            input.focus();
        });
    });

    // 3. Animate similarity progress bars smoothly on page load
    document.querySelectorAll(".progress-fill[data-width]").forEach((bar) => {
        const targetWidth = bar.getAttribute("data-width");
        requestAnimationFrame(() => {
            bar.style.width = `${targetWidth}%`;
        });
    });

    // 4. AJAX feedback submission so users get instant visual confirmation
    document.querySelectorAll(".feedback-form").forEach((form) => {
        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            const statusEl = form.querySelector(".feedback-status");
            const submitBtn = form.querySelector("button[type='submit']");

            const payload = {
                topic_id: form.querySelector("input[name='topic_id']").value,
                project_title: form.querySelector("input[name='project_title']").value,
                rating: form.querySelector("select[name='rating']").value,
                comment: form.querySelector("input[name='comment']").value,
            };

            if (!payload.rating) {
                if (statusEl) statusEl.textContent = "Please choose a rating.";
                return;
            }

            if (submitBtn) submitBtn.disabled = true;
            try {
                const resp = await fetch(form.action, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                });
                const data = await resp.json();
                if (data.ok) {
                    if (statusEl) {
                        statusEl.textContent = `Saved (${payload.rating})`;
                        statusEl.style.color = "#065f46";
                    }
                } else {
                    if (statusEl) {
                        statusEl.textContent = data.error || "Could not save feedback.";
                        statusEl.style.color = "#991b1b";
                    }
                }
            } catch (_err) {
                form.submit();
            } finally {
                if (submitBtn) submitBtn.disabled = false;
            }
        });
    });
});
