# Dashboard

```bash
uv sync --extra app --extra highs   # plus --extra gurobi
uv run linearmilpopt app
```

The dashboard is a thin Streamlit layer over the same objects the CLI uses:
presets are the TOML files in `configs/`, widgets are generated from each
model's pydantic options, and the *Model & export* tab writes the current
settings back as a TOML config, so every interactive run is reproducible from
the command line.

## German city maps

Transport, facility location, travelling salesman (including the subtour replay)
and vehicle routing share a borderless map of Germany. The country outline and
federal states stay fixed as the solution changes. In vehicle routing, select
a route in the legend to toggle its visibility. Each route shows load and capacity.

## German transport overview

Choose **Transport** and the **transport_de_cities** preset, then press **Solve**
in the sidebar. Select a depot to highlight its outgoing shipments. Hover over
a customer for the supplying depots and their contributions. The HTML export
always includes the entire network.

Squares show depots and circles show customers. Marker sizes reflect capacity
and demand within each group. Line width scales with the square root of shipment
volume. Longer links have direction arrows. Links connect endpoints directly,
even when the objective uses road distances. One demand unit represents a
thousand residents.

The map uses a local equirectangular projection centred at 51.2° N, 10.5° E.
The packaged GeoJSON contains simplified national and federal state boundaries
from [Natural Earth](https://www.naturalearthdata.com/). Rendering the German
map requires no external map service.

Expand **Analysis** for the shipment matrix and available shadow prices.
**Model & export** contains the detailed model statistics and configuration.

::: linearmilpopt.app.logic
