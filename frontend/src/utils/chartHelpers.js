import { ColorType, CrosshairMode, LineStyle } from 'lightweight-charts';

const LIGHT_CHART_COLORS = {
  primary: '#0f6e51',
  primaryContainer: '#15805f',
  historical: '#111312',
  areaTop: 'rgba(15, 110, 81, 0.20)',
  areaBottom: 'rgba(15, 110, 81, 0.0)',
  downAreaTop: 'rgba(180, 35, 52, 0.20)',
  downAreaBottom: 'rgba(180, 35, 52, 0.02)',
  up: '#0f6e51',
  down: '#b42334',
  tertiary: '#b42334',
  secondary: '#9a5b13',
  sma: '#9a5b13',
  volume: 'rgba(15, 110, 81, 0.28)',
  bandUpper: 'rgba(15, 110, 81, 0.52)',
  bandLower: 'rgba(180, 35, 52, 0.52)',
  text: '#5a615d',
  grid: 'rgba(17, 19, 18, 0.06)',
  crosshair: 'rgba(15, 110, 81, 0.35)',
  crosshairLabelBg: '#0f6e51',
  quadLead: 'rgba(15, 110, 81, 0.065)',
  quadMid: 'rgba(154, 91, 19, 0.045)',
  quadLag: 'rgba(180, 35, 52, 0.065)',
  surfaceStroke: '#ffffff',
};

const DARK_CHART_COLORS = {
  primary: '#34c78b',
  primaryContainer: '#28a371',
  historical: '#d4d4d8',
  areaTop: 'rgba(52, 199, 139, 0.22)',
  areaBottom: 'rgba(52, 199, 139, 0.0)',
  downAreaTop: 'rgba(240, 106, 120, 0.24)',
  downAreaBottom: 'rgba(240, 106, 120, 0.02)',
  up: '#34c78b',
  down: '#f06a78',
  tertiary: '#f06a78',
  secondary: '#e5a94c',
  sma: '#e5a94c',
  volume: 'rgba(52, 199, 139, 0.30)',
  bandUpper: 'rgba(52, 199, 139, 0.58)',
  bandLower: 'rgba(240, 106, 120, 0.58)',
  text: '#9a9aa0',
  grid: 'rgba(255, 255, 255, 0.065)',
  crosshair: 'rgba(52, 199, 139, 0.42)',
  crosshairLabelBg: '#133b2c',
  quadLead: 'rgba(52, 199, 139, 0.075)',
  quadMid: 'rgba(229, 169, 76, 0.05)',
  quadLag: 'rgba(240, 106, 120, 0.075)',
  surfaceStroke: '#161617',
};

export function getChartColors(theme = 'light') {
  return theme === 'dark' ? DARK_CHART_COLORS : LIGHT_CHART_COLORS;
}

/** Re-apply active theme colors across Lightweight Charts instances and their series. */
export function applyChartTheme(charts, series = {}, theme = 'light') {
  const nextColors = getChartColors(theme);
  const themedOpts = getLightChartOptions({}, theme);
  const chartStyle = {
    layout: themedOpts.layout,
    grid: themedOpts.grid,
    crosshair: themedOpts.crosshair,
  };

  charts.forEach((chart) => {
    if (chart) chart.applyOptions(chartStyle);
  });

  if (series.line) {
    series.line.applyOptions({
      lineColor: nextColors.primary,
      topColor: nextColors.areaTop,
      bottomColor: nextColors.areaBottom,
    });
  }
  if (series.candle) {
    series.candle.applyOptions({
      upColor: nextColors.up,
      downColor: nextColors.down,
      wickUpColor: nextColors.up,
      wickDownColor: nextColors.down,
    });
  }
  if (series.sma) {
    series.sma.applyOptions({ color: nextColors.sma });
  }
  if (series.volume) {
    series.volume.applyOptions({ color: nextColors.volume });
  }
}

export function getLightChartOptions(overrides = {}, theme = 'light') {
  const colors = getChartColors(theme);
  return {
    layout: {
      background: { type: ColorType.Solid, color: 'transparent' },
      textColor: colors.text,
      fontFamily: "'Schibsted Grotesk', -apple-system, 'Segoe UI', sans-serif",
      fontSize: 11,
      attributionLogo: false,
    },
    grid: {
      vertLines: { color: colors.grid },
      horzLines: { color: colors.grid },
    },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: {
        color: colors.crosshair,
        style: LineStyle.Dashed,
        labelBackgroundColor: colors.crosshairLabelBg,
      },
      horzLine: {
        color: colors.crosshair,
        style: LineStyle.Dashed,
        labelBackgroundColor: colors.crosshairLabelBg,
      },
    },
    rightPriceScale: { borderVisible: false },
    timeScale: {
      borderVisible: false,
      timeVisible: false,
      fixLeftEdge: true,
      fixRightEdge: true,
    },
    ...overrides,
  };
}

export function bindResponsiveCharts(chartRefs, containerRefs, extraSelector = null) {
  const handleResize = () => {
    chartRefs.forEach((chartRef, idx) => {
      const container = containerRefs[idx]?.current;
      if (chartRef.current && container && container.clientWidth > 0) {
        chartRef.current.applyOptions({ width: container.clientWidth });
      }
    });
  };

  const resizeObserver = new ResizeObserver(handleResize);
  containerRefs.forEach((ref) => {
    if (ref.current) resizeObserver.observe(ref.current);
  });

  if (extraSelector) {
    const extraEl = document.querySelector(extraSelector);
    if (extraEl) resizeObserver.observe(extraEl);
  }

  window.addEventListener('resize', handleResize);

  return () => {
    window.removeEventListener('resize', handleResize);
    resizeObserver.disconnect();
    chartRefs.forEach((ref) => {
      if (ref.current) {
        try {
          ref.current.remove();
        } catch (err) {
          console.warn('Chart disposal warning:', err);
        }
        ref.current = null;
      }
    });
  };
}
