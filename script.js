/**
 * EduPredict AI - Frontend Interactive Script
 * Handles real-time input synchronization, form validation, and button states.
 */

document.addEventListener("DOMContentLoaded", () => {
    // 1. Synchronize Range Sliders and Score Displays
    const scoreConfigs = [
        { sliderId: "reading_slider", numberId: "reading_score", displayId: "reading_val" },
        { sliderId: "writing_slider", numberId: "writing_score", displayId: "writing_val" }
    ];

    scoreConfigs.forEach(({ sliderId, numberId, displayId }) => {
        const slider = document.getElementById(sliderId);
        const numberInput = document.getElementById(numberId);
        const display = document.getElementById(displayId);

        if (!slider || !numberInput) return;

        // When slider moves, update number input and pill
        slider.addEventListener("input", (e) => {
            const val = e.target.value;
            numberInput.value = val;
            if (display) display.textContent = val;
        });

        // When number input changes, update slider and pill
        numberInput.addEventListener("input", (e) => {
            let val = parseInt(e.target.value, 10);
            if (isNaN(val)) val = 0;
            if (val < 0) val = 0;
            if (val > 100) val = 100;

            slider.value = val;
            if (display) display.textContent = val;
        });
    });

    // 2. Form Submission & Loading State
    const predictionForm = document.getElementById("prediction-form");
    const submitBtn = document.getElementById("btn-submit");

    if (predictionForm && submitBtn) {
        predictionForm.addEventListener("submit", (e) => {
            // Client-side range validation
            const readingInput = document.getElementById("reading_score");
            const writingInput = document.getElementById("writing_score");

            const readingVal = parseFloat(readingInput ? readingInput.value : 0);
            const writingVal = parseFloat(writingInput ? writingInput.value : 0);

            if (readingVal < 0 || readingVal > 100 || writingVal < 0 || writingVal > 100) {
                e.preventDefault();
                alert("Please enter reading and writing scores between 0 and 100.");
                return;
            }

            // Animate button into loading state
            submitBtn.disabled = true;
            submitBtn.innerHTML = `
                <svg style="animation: spin 1s linear infinite; width: 20px; height: 20px;" viewBox="0 0 24 24" fill="none">
                    <circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4" stroke-opacity="0.3"></circle>
                    <path fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"></path>
                </svg>
                <span>Analyzing Features & Predicting...</span>
            `;

            // Inject CSS keyframe for spinner if not present
            if (!document.getElementById("spin-animation-style")) {
                const style = document.createElement("style");
                style.id = "spin-animation-style";
                style.textContent = `
                    @keyframes spin {
                        0% { transform: rotate(0deg); }
                        100% { transform: rotate(360deg); }
                    }
                `;
                document.head.appendChild(style);
            }
        });
    }
});
