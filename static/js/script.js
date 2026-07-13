// Smart Lender — client interactions
(function () {
  const GAUGE_CIRCUMFERENCE = 389.6; // 2 * PI * 62

  const navToggle = document.getElementById("navToggle");
  const mainNav = document.querySelector(".main-nav");
  if (navToggle && mainNav) {
    navToggle.addEventListener("click", () => {
      const isOpen = mainNav.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
      mainNav.style.display = isOpen ? "flex" : "";
    });
  }

  const form = document.getElementById("predictForm");
  if (!form) return;

  const submitBtn = document.getElementById("submitBtn");
  const verdictPanel = document.getElementById("verdictPanel");
  const gaugeFill = document.getElementById("gaugeFill");
  const gaugePct = document.getElementById("gaugePct");
  const stampEl = document.getElementById("stampEl");
  const stampSub = document.getElementById("stampSub");
  const barApprove = document.getElementById("barApprove");
  const barDecline = document.getElementById("barDecline");
  const numApprove = document.getElementById("numApprove");
  const numDecline = document.getElementById("numDecline");

  function setGauge(pct, approved) {
    const offset = GAUGE_CIRCUMFERENCE - (GAUGE_CIRCUMFERENCE * pct) / 100;
    gaugeFill.style.stroke = approved ? "#1f6f4a" : "#b6503f";
    requestAnimationFrame(() => {
      gaugeFill.style.strokeDashoffset = String(offset);
    });
    gaugePct.textContent = `${pct.toFixed(1)}%`;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    submitBtn.disabled = true;
    submitBtn.textContent = "Underwriting…";

    const data = Object.fromEntries(new FormData(form).entries());

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
      const result = await res.json();
      if (!res.ok) throw new Error(result.error || "Prediction failed");

      verdictPanel.classList.add("show");
      stampEl.textContent = result.approved ? "APPROVED" : "DECLINED";
      stampEl.className = "stamp " + (result.approved ? "approve" : "decline");
      stampSub.innerHTML = `File <span class="mono">${result.loan_id}</span> &middot; ${result.confidence}% confidence &middot; scored by <span class="mono">${result.model_used}</span>`;

      setGauge(result.confidence, result.approved);

      barApprove.style.width = result.probability_approved + "%";
      barDecline.style.width = result.probability_rejected + "%";
      numApprove.textContent = result.probability_approved + "%";
      numDecline.textContent = result.probability_rejected + "%";

      verdictPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      verdictPanel.classList.add("show");
      stampEl.textContent = "ERROR";
      stampEl.className = "stamp decline";
      stampSub.textContent = err.message || "Something went wrong. Please check your inputs and try again.";
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Submit for underwriting";
    }
  });
})();
