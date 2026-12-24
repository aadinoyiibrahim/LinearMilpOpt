"""Portable Plotly image settings shared by Streamlit and browser reports."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go


def image_options(fig: go.Figure, filetype: str = "png") -> dict[str, Any]:
    """Export at a stable width regardless of viewport or collapsed containers."""
    if filetype not in ("png", "svg"):
        raise ValueError("Choose png or svg")
    return {
        "format": filetype,
        "width": 1080,
        "height": fig.layout.height or 620,
        "scale": 3 if filetype == "png" else 1,
    }


def chart_config(fig: go.Figure, filetype: str = "png") -> dict[str, Any]:
    """Configure the camera button without changing the displayed figure."""
    return {
        "displaylogo": False,
        "responsive": True,
        "toImageButtonOptions": image_options(fig, filetype),
    }


# Keep the current zoom, visible traces and replay frame when saving.
REPORT_ACTIONS = """
<script>
document.addEventListener("click", async event => {
  const button = event.target.closest("button[data-format]");
  if (!button) return;
  const section = button.closest("section");
  const plot = section.querySelector(".js-plotly-plot");
  const format = button.dataset.format;
  const index = Array.from(document.querySelectorAll("section")).indexOf(section) + 1;
  const options = {...plot._context.toImageButtonOptions, format,
                   scale:format === "png" ? 3 : 1, filename:"figure-" + index};
  button.disabled = true;
  try {
    await Plotly.downloadImage(plot, options);
  } catch (error) {
    section.querySelector("output").textContent = "Export failed. " + error.message;
  } finally {
    button.disabled = false;
  }
});
</script>"""
