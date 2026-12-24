# Dashboard

```bash
uv sync --extra app --extra highs   # plus --extra gurobi
uv run linearmilpopt app
```

Choose **Problem** and **Data source**. For benchmark libraries, select
**Instance** to load the matching TOML defaults from `configs/`. German cities
and synthetic data have editable **Instance settings** instead. Use
**Model settings** and **Solver settings** to adjust the defaults.

When multiple configurations share a dataset, **Model settings → Configuration**
lists the alternatives. For example, OR-Library's **cap41** has **Standard**
and **Textbook** settings. Download the current TOML file under **Model & export**
to reproduce the run from the command line.

## Appearance and downloads

**Dark mode** changes the dashboard, controls, chart backgrounds and HTML
report for the current session. Switch it off for white plots. Changing the
theme or display controls reuses the stored solution.

Choose **Figure downloads → Camera format** and use the camera on a chart.
SVG preserves vector paths for maps and line charts. Plotly may embed raster
layers in SVG for heatmaps. PNG renders at three times the 1080-pixel export
width. The downloaded HTML embeds Plotly and includes both formats for each
figure. Use **Print / Save PDF** in the report and choose the browser's PDF
destination. Enable background graphics to preserve dark colours.

## German city maps

Transport, facility location, travelling salesman (including the subtour replay)
and vehicle routing share a borderless map of Germany. The country outline and
federal states stay fixed as the solution changes. After solving, use
**Map layers** to hide city labels or state boundaries across the map, replay
and HTML export. In vehicle routing, select
a route in the legend to toggle its visibility. Each route uses the same ID and colour on the map and its vehicle load bar.

## Vehicle routing

Select **Vehicle routing (MILP) → CVRPLIB** and pick one of seven benchmark
instances. The sidebar shows customer count, fleet size, vehicle capacity and
the reference optimum. For a quick benchmark start with **A-n33-k5**. Larger instances can take longer to
prove optimality. Check the solve status and gap before comparing costs.

On wide screens the route map and loads share a row. On phones the map
appears first. Hover over a customer for its route and stop number, or a load
bar for the route cost and number of stops. The dotted line marks capacity.

### Comparing vehicle routing runs

**Compare backends** runs each installed solver in sequence. **Formulations**
uses the selected backend for two solves per formulation, first the LP
relaxation and then the integer model. Both tabs have their own **Seconds per
solve** control. It defaults to ten seconds or the shorter sidebar limit.
The sidebar limit still applies to **Solution**.

The first row appears while the next run is in progress. HiGHS may require
many cut rounds to enforce vehicle capacities. A time limit can leave a valid
plan without a proof of optimality, or no validated plan at all. The latter
has no objective in the table. Increase the comparison limit for a longer
search. The root gap compares the LP bound with the best plan found for that
formulation, while the solver gap measures progress towards proving optimality.

## German transport overview

Choose **Transport (LP) → German cities (GeoNames)**, then press **Solve**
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

Expand **Analysis** to inspect the solution.

- **Allocations** groups customers by the depot supplying the largest amount.
  Select shipment quantity, fraction of customer demand, fraction of depot
  capacity or transport cost. Blank cells indicate unused connections.
- **Routes** lists active shipments, distance and cost, with a CSV download.
- **Marginal costs** ranks the ten largest demand shadow prices when duals
  are available. Choose **Show all customers** for the full ranking. Each
  shadow price is a local sensitivity while the current LP basis remains valid.

The HTML report includes the full ranking and the quantity matrix. Use the
camera to export another matrix view or the highlighted network.

**Model & export** contains the detailed model statistics and configuration.

::: linearmilpopt.app.logic
