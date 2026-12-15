/* About page — Editable local team roster with zero invented names */
(function () {
  "use strict";

  const { readJsonScript, escapeHtml, toast } = window.MLStudio;
  const STORAGE_KEY = "mlstudio-team-roster-v1";

  function init() {
    const defaults = readJsonScript("teamSlotsDefault", []);
    const grid = document.getElementById("teamGrid");
    const addBtn = document.getElementById("teamAddBtn");
    const exportBtn = document.getElementById("teamExportBtn");
    const resetBtn = document.getElementById("teamResetBtn");

    const modal = document.getElementById("teamModal");
    const modalClose = document.getElementById("teamModalClose");
    const cancelBtn = document.getElementById("teamCancelBtn");
    const deleteBtn = document.getElementById("teamDeleteBtn");
    const form = document.getElementById("teamEditForm");

    const idInput = document.getElementById("teamSlotId");
    const nameInput = document.getElementById("teamMemberName");
    const trackInput = document.getElementById("teamMemberTrack");
    const roleInput = document.getElementById("teamMemberRole");
    const notesInput = document.getElementById("teamMemberNotes");

    function loadRoster() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed)) return parsed;
        }
      } catch (_) {
        /* fallback to defaults */
      }
      return defaults.map((d) => ({ ...d }));
    }

    let roster = loadRoster();

    function saveRoster() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(roster));
      } catch (_) {
        /* ignore storage quota */
      }
    }

    function initials(slot) {
      if (slot.name && slot.name.trim()) {
        return slot.name
          .trim()
          .split(/\s+/)
          .slice(0, 2)
          .map((p) => p[0].toUpperCase())
          .join("");
      }
      return (slot.track || "TM").slice(0, 2).toUpperCase();
    }

    function render() {
      grid.innerHTML = roster
        .map((slot) => {
          const hasName = Boolean(slot.name && slot.name.trim());
          return `
            <article class="glass-panel team-card">
              <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
                <div class="team-avatar" aria-hidden="true">${escapeHtml(initials(slot))}</div>
                <span class="badge ${hasName ? "badge-teal" : "badge-neutral"}">${escapeHtml(slot.track || "Team")}</span>
              </div>
              <h3 style="font-size:1.05rem;">${hasName ? escapeHtml(slot.name) : '<span class="text-muted">Unassigned Slot</span>'}</h3>
              <p style="font-size:0.86rem; font-weight:600; color:var(--text-primary);">${escapeHtml(slot.role)}</p>
              <p class="text-muted" style="font-size:0.78rem;">${escapeHtml(slot.notes || "")}</p>
              <button type="button" class="btn btn-ghost btn-sm mt-1" data-edit-slot="${escapeHtml(slot.id)}">Edit Slot</button>
            </article>`;
        })
        .join("");
    }

    function openModal(slot) {
      idInput.value = slot.id || "";
      nameInput.value = slot.name || "";
      trackInput.value = slot.track || "";
      roleInput.value = slot.role || "";
      notesInput.value = slot.notes || "";
      deleteBtn.classList.toggle("hidden", !roster.some((s) => s.id === slot.id));
      modal.classList.remove("hidden");
      nameInput.focus();
    }

    function closeModal() {
      modal.classList.add("hidden");
    }

    grid.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-edit-slot]");
      if (!btn) return;
      const slot = roster.find((s) => s.id === btn.dataset.editSlot);
      if (slot) openModal(slot);
    });

    addBtn.addEventListener("click", () => {
      openModal({ id: `slot-${Date.now()}`, track: "", role: "", name: "", notes: "" });
    });

    modalClose.addEventListener("click", closeModal);
    cancelBtn.addEventListener("click", closeModal);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !modal.classList.contains("hidden")) closeModal();
    });

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const id = idInput.value || `slot-${Date.now()}`;
      const entry = {
        id,
        name: nameInput.value.trim(),
        track: trackInput.value.trim(),
        role: roleInput.value.trim(),
        notes: notesInput.value.trim(),
      };
      const idx = roster.findIndex((s) => s.id === id);
      if (idx >= 0) roster[idx] = entry;
      else roster.push(entry);
      saveRoster();
      render();
      closeModal();
      toast("Team slot saved locally in browser.", "success", 2200);
    });

    deleteBtn.addEventListener("click", () => {
      const id = idInput.value;
      roster = roster.filter((s) => s.id !== id);
      saveRoster();
      render();
      closeModal();
      toast("Team slot removed.", "info", 2000);
    });

    exportBtn.addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(roster, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "ml-studio-team.json";
      a.click();
      URL.revokeObjectURL(url);
      toast("Exported ml-studio-team.json", "success", 2200);
    });

    resetBtn.addEventListener("click", () => {
      roster = defaults.map((d) => ({ ...d }));
      try {
        localStorage.removeItem(STORAGE_KEY);
      } catch (_) {
        /* ignore */
      }
      render();
      toast("Team roster reset to blank template slots.", "info", 2200);
    });

    render();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
