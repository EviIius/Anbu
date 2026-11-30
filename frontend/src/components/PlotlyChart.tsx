import React, { useEffect, useRef } from "react";
// @ts-expect-error plotly.js-basic-dist-min does not ship TypeScript definitions
import Plotly from "plotly.js-basic-dist-min";

interface PlotlyChartProps {
  data: Record<string, unknown>[];
  layout: Record<string, unknown>;
  height?: number;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({ data, layout, height = 380 }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#0d1628",
      font: { color: "#cbd5e1", family: "Inter, system-ui, sans-serif", size: 11.5 },
      margin: { t: 28, r: 22, b: 44, l: 58 },
      hovermode: "x unified",
      hoverlabel: {
        bgcolor: "#0f172a",
        bordercolor: "#334155",
        font: { color: "#f8fafc", size: 12 },
      },
      ...layout,
    };

    Plotly.react(el, data, mergedLayout, {
      responsive: true,
      displayModeBar: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    });

    const observer = new ResizeObserver(() => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
    };
  }, [data, layout]);

  return <div ref={containerRef} style={{ width: "100%", height: `${height}px` }} />;
};
