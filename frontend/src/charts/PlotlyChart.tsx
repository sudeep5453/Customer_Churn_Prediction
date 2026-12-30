import React, { useEffect, useRef } from "react";
import { useTheme } from "@/hooks/useTheme";

interface PlotlyChartProps {
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  height?: number;
  className?: string;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout = {},
  height = 340,
  className = "",
}) => {
  const ref = useRef<HTMLDivElement | null>(null);
  const { theme } = useTheme();

  useEffect(() => {
    let active = true;
    const node = ref.current;
    if (!node) return;

    import("plotly.js-dist-min").then((PlotlyMod) => {
      if (!active || !ref.current) return;
      const Plotly = PlotlyMod.default || PlotlyMod;
      const isDark = theme === "dark";
      const baseLayout = {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: isDark ? "#CBD5E1" : "#334155", family: "Inter, sans-serif", size: 11 },
        margin: { t: 28, r: 24, b: 48, l: 130 },
        height,
        xaxis: { gridcolor: isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)", zerolinecolor: isDark ? "#475569" : "#94A3B8" },
        yaxis: { gridcolor: isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)", automargin: true },
        ...layout,
      };
      Plotly.newPlot(ref.current, data, baseLayout, {
        responsive: true,
        displayModeBar: false,
      });
    });

    return () => {
      active = false;
      if (node) {
        import("plotly.js-dist-min").then((PlotlyMod) => {
          const Plotly = PlotlyMod.default || PlotlyMod;
          Plotly.purge(node);
        });
      }
    };
  }, [data, layout, height, theme]);

  return <div ref={ref} className={`w-full ${className}`} style={{ minHeight: height }} />;
};
