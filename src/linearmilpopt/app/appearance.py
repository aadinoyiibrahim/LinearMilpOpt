"""Session-local dashboard colours, including Streamlit controls and popovers."""

import base64
from functools import cache
from html import escape
from pathlib import Path

from linearmilpopt.viz.theme import palette

ASSETS = Path(__file__).parent / "assets"


@cache
def _image(name: str) -> str:
    """Embed a packaged brand asset so it also works offline."""
    return "data:image/png;base64," + base64.b64encode((ASSETS / name).read_bytes()).decode("ascii")


def sidebar_logo() -> str:
    """Full project logo for the settings panel."""
    return f'<div class="lmo-logo"><img src="{_image("logo.png")}" alt="Linear and Mixed-Integer Optimization Tool"></div>'


def page_header(title: str, dataset: str, variables: int, constraints: int) -> str:
    """Show the problem and size of the active model above the navigation."""
    problem, _, family = title.partition(" (")
    return f"""
    <div class="lmo-header">
      <div class="lmo-context">
        <div class="lmo-brand"><img src="{_image("logo_mark.png")}" alt="">LinearMilpOpt</div>
        <div class="lmo-title"><h1>{escape(problem)}</h1><span>{escape(family.rstrip(")"))}</span></div>
        <div class="lmo-dataset">{escape(dataset)}</div>
      </div>
      <dl class="lmo-size">
        <div><dt>Variables</dt><dd>{variables:,}</dd></div>
        <div><dt>Constraints</dt><dd>{constraints:,}</dd></div>
      </dl>
    </div>"""


def stylesheet(dark: bool) -> str:
    """Return CSS without changing global Streamlit settings for other users."""
    p = palette(dark)
    scheme = "dark" if dark else "light"
    logo_filter = "invert(1)" if dark else "none"
    table_filter = "invert(1) hue-rotate(180deg)" if dark else "none"
    return f"""<style>
    :root {{color-scheme:{scheme};}}
    .lmo-logo {{text-align:center;line-height:0;padding:0 0 16px;border-bottom:1px solid {p.grid};}}
    .lmo-logo img {{width:min(210px,100%);height:auto;filter:{logo_filter};}}
    .lmo-header {{display:flex;align-items:center;justify-content:space-between;gap:14px;
      color:{p.ink};padding:10px 0 4px;flex-wrap:wrap;}}
    .lmo-context {{min-width:0;}}
    .lmo-brand {{display:flex;align-items:center;gap:8px;font-size:14px;letter-spacing:.02em;
      color:{p.customer};font-weight:650;margin-bottom:5px;}}
    .lmo-brand img {{display:none;width:36px;height:24px;object-fit:cover;filter:{logo_filter};}}
    body:not(:has([data-testid="stSidebar"][aria-expanded="true"])) .lmo-brand img {{display:block;}}
    .lmo-title {{display:flex;align-items:center;gap:12px;}}
    .lmo-header .lmo-title h1 {{font-size:clamp(25px,2.4vw,36px);line-height:1.13;
      font-weight:650;letter-spacing:-.035em;margin:0;padding:0;}}
    .lmo-title span {{background:{p.land};color:{p.ink_secondary};padding:3px 9px;
      font-size:12px;letter-spacing:.06em;font-weight:650;border-radius:6px;}}
    .lmo-dataset {{color:{p.ink_secondary};font-size:15px;margin-top:6px;overflow-wrap:anywhere;}}
    .lmo-size {{display:flex;margin:0;gap:24px;font-variant-numeric:tabular-nums;}}
    .lmo-size div {{display:flex;flex-direction:column;gap:2px;}}
    .lmo-size div+div {{border-left:1px solid {p.axis};padding-left:24px;}}
    .lmo-size dt {{color:{p.ink_secondary};font-size:14px;font-weight:400;}}
    .lmo-size dd {{font-size:25px;font-weight:600;line-height:1.1;margin:0;}}
    @media (max-width: 800px) {{
      .lmo-brand img {{display:block;}}
      .lmo-header {{padding-top:2px;gap:10px;}}
    }}
    @media (max-width: 600px) {{
      .lmo-size {{width:100%;gap:16px;}}
      .lmo-size div {{flex-direction:row;align-items:center;gap:6px;}}
      .lmo-size div+div {{padding-left:16px;}}
      .lmo-size dd {{font-size:15px;}}
      .lmo-dataset {{font-size:14px;}}
    }}
    [data-testid="stApp"], [data-testid="stHeader"], [data-testid="stMain"] {{
      background:{p.surface}; color:{p.ink};
    }}
    [data-testid="stSidebar"], [data-testid="stSidebarHeader"],
    [data-testid="stBottom"], [data-testid="stToolbar"] {{
      background:{p.page}; color:{p.ink};
    }}
    [data-testid="stApp"] :is(h1,h2,h3,h4,label,summary,[data-testid="stMetricValue"],
       [data-testid="stWidgetLabel"],[data-testid="stMarkdownContainer"],[data-testid="stIconMaterial"]) {{
      color:inherit;
    }}
    [data-testid="stCaptionContainer"] {{color:{p.ink_secondary};}}
    [role="tab"],[data-baseweb="tab"] {{color:{p.ink_secondary} !important;}}
    [data-testid="stMain"] .block-container {{padding-top:4.2rem;}}
    [data-testid="stSelectbox"] [role="group"], [data-testid="stNumberInput"] [role="group"],
    [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] input,
    [data-testid="stSelectbox"] button, .react-aria-Popover {{
      background:{p.land} !important; color:{p.ink} !important;
      -webkit-text-fill-color:{p.ink};border-color:{p.axis};
    }}
    [data-testid="stSelectbox"] svg, [data-testid="stTooltipHoverTarget"] svg {{color:{p.ink_secondary};}}
    [role="option"] [data-item-hl] {{color:{p.ink};}}
    [role="option"][data-focused] {{background:{p.land};}}
    [role="tab"][aria-selected="true"], [data-baseweb="tab"][aria-selected="true"] {{color:{p.flow} !important;}}
    [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
    [data-baseweb="popover"] > div, [data-baseweb="menu"], [role="listbox"],
    [role="option"], [data-testid="stExpander"] details,
    button[kind="secondary"],button[kind="header"],button[kind="headerNoPadding"],
    [data-testid="stNumberInput"] button {{
      background-color:{p.surface};color:{p.ink};border-color:{p.axis};
    }}
    [role="option"]:hover, [role="option"][aria-selected="true"],
    button[kind="secondary"]:hover, [data-testid="stExpander"] summary:hover {{
      background-color:{p.land};color:{p.ink};
    }}
    [data-baseweb="select"] svg, [data-baseweb="input"] input,
    [data-baseweb="select"] input {{color:{p.ink};fill:currentColor;-webkit-text-fill-color:{p.ink};}}
    [data-testid="stAlertContainer"] {{color:{p.ink};}}
    [data-testid="stCode"] pre, [data-testid="stCode"] code,
    [data-testid="stCode"] span {{background:{p.page} !important;color:{p.ink_secondary} !important;}}
    [data-testid="stDataFrame"] {{filter:{table_filter};}}
    @media (max-width: 640px) {{
      [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
        display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0.6rem;
      }}
      [data-testid="stColumn"]:has([data-testid="stMetric"]) {{
        width:100% !important;min-width:0 !important;
      }}
      [data-testid="stMetricValue"] {{font-size:clamp(18px,5.6vw,26px);}}
      [data-testid="stMetricValue"] > div {{font-size:inherit;}}
    }}
    </style>"""
