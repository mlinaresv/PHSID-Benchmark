// tabs.js — switches between the "Run" and "Benchmark metric" tabs.

export function initTabs({ onMetricTabShown } = {}) {
    const tabBtnRun = document.getElementById('tab-btn-run');
    const tabBtnMetric = document.getElementById('tab-btn-metric');
    const tabRun = document.getElementById('tab-run');
    const tabMetric = document.getElementById('tab-metric');
  
    // Show one tab ("run" or "metric") and hide the other.
    function activateTab(name) {
      const isRun = name === 'run';
  
      // Keep ARIA state and visible panel in sync.
      tabBtnRun.setAttribute('aria-selected', String(isRun));
      tabBtnMetric.setAttribute('aria-selected', String(!isRun));
      tabRun.classList.toggle('is-active', isRun);
      tabMetric.classList.toggle('is-active', !isRun);
  
      // Let the caller react (used to lazy-load the metrics table).
      if (!isRun && onMetricTabShown) {
        onMetricTabShown();
      }
    }
  
    tabBtnRun.addEventListener('click', () => activateTab('run'));
    tabBtnMetric.addEventListener('click', () => activateTab('metric'));
  }