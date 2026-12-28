
/* ECHO — instrument controller. Expects the waveform-enabled app.py. */
document.addEventListener('DOMContentLoaded', () => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const names = {
    person: 'HUMAN MOVEMENT',
    impact: 'IMPACT',
    machine: 'MACHINE ACTIVITY',
    machine_fault: 'MACHINE FAULT',
    ground_movement: 'GROUND MOVEMENT'
  };
  const states = ['ready', 'vibration', 'analyzing', 'result'];

  const ui = {
    singleTab: $('mode-single'), mixedTab: $('mode-mixed'),
    singleControls: $('single-controls'), mixedControls: $('mixed-controls'),
    single: $('single-event-select'), a: $('mixed-event-a'), b: $('mixed-event-b'),
    balance: $('mix-balance'), balanceA: $('balance-a-value'), balanceB: $('balance-b-value'),
    run: $('start-button'), reset: $('restart-button'), error: $('scenario-error'),
    predictions: $('prediction-results'), message: $('semantic-message'),
    scores: $('model-scores'), outcome: $('facilitator-results'),
    expected: $('expected-label'), predicted: $('predicted-label'), comparison: $('comparison-label'),
    mode: $('hud-mode'), device: $('device-status'), live: $('status-announcement'),
    canvas: $('vibration-waveform')
  };

  const absent = Object.entries(ui).filter(([, el]) => !el).map(([key]) => key);
  if (absent.length) {
    console.error('ECHO: Missing HTML IDs:', absent);
    return;
  }

  let mode = 'single';
  let running = false;
  let currentState = '';
  let selected = null;
  let signal = null;
  let signalId = null;
  let duration = 0;
  let serverElapsed = 0;
  let syncedAt = 0;
  let animation = null;
  let runToken = 0;

  function error(text) {
    ui.error.textContent = text;
    ui.error.hidden = false;
    console.error('ECHO:', text);
  }

  function clearError() {
    ui.error.hidden = true;
    ui.error.textContent = '';
  }

  function setState(value) {
    if (!states.includes(value) || currentState === value) return;
    currentState = value;
    for (const name of states) {
      const section = $(`state-${name}`);
      if (section) section.hidden = name !== value;
    }
    const announcements = {
      ready: 'System ready. Monitoring environment.',
      vibration: 'Physical signal active. Feel the vibration.',
      analyzing: 'Vibration finished. Analyzing signal.',
      result: 'Event classified. Interpretation ready.'
    };
    ui.live.textContent = announcements[value];
    document.body.dataset.echoState = value;
  }

  function setMode(value) {
    if (running) return;
    mode = value;
    const single = value === 'single';
    ui.singleControls.hidden = !single;
    ui.mixedControls.hidden = single;
    ui.singleTab.classList.toggle('active', single);
    ui.mixedTab.classList.toggle('active', !single);
    ui.singleTab.setAttribute('aria-pressed', String(single));
    ui.mixedTab.setAttribute('aria-pressed', String(!single));
    ui.mode.textContent = `MODE: ${single ? 'SINGLE' : 'MIXED'} EVENT${single ? '' : 'S'}`;
    clearError();
  }

  function updateBalance() {
    const first = Number(ui.balance.value);
    ui.balanceA.textContent = `${first}%`;
    ui.balanceB.textContent = `${100 - first}%`;
    ui.balance.setAttribute(
      'aria-valuetext',
      `${first}% input A, ${100 - first}% input B`
    );
  }

  function getScenario() {
    if (mode === 'single') {
      return { mode, events: [ui.single.value] };
    }
    if (ui.a.value === ui.b.value) {
      throw Error('Select two different input classes.');
    }
    return {
      mode,
      events: [ui.a.value, ui.b.value],
      balance: Number(ui.balance.value)
    };
  }

  function formatNames(labels) {
    return labels
      .map((name) => names[name] || name.toUpperCase())
      .join(' + ');
  }

  function showResult(result) {
    const labels = result?.predictions;

    if (
      !Array.isArray(labels) ||
      labels.length < 1 ||
      labels.length > 2
    ) {
      throw Error('The model returned an invalid prediction.');
    }

    ui.predictions.replaceChildren();

    labels.forEach((label) => {
      const heading = document.createElement('h3');
      heading.className = 'prediction';
      heading.textContent = names[label] || label.toUpperCase();
      ui.predictions.appendChild(heading);
    });

    // Random Forest scores are not calibrated probabilities.
    ui.message.textContent =
      result.message || 'Environmental event detected';

    ui.scores.replaceChildren();

    const scoreText = labels
      .filter((label) => Number.isFinite(result.scores?.[label]))
      .map((label) =>
        `${names[label] || label.toUpperCase()} · MODEL SCORE ` +
        `${(result.scores[label] * 100).toFixed(1)}%`
      );

    ui.scores.textContent = scoreText.join('   /   ');
    ui.scores.hidden = scoreText.length === 0;

    const actual = [...new Set(labels)].sort();
    const expected = [...new Set(selected.events)].sort();

    const match =
      actual.length === expected.length &&
      actual.every((x, i) => x === expected[i]);

    ui.expected.textContent = formatNames(selected.events);
    ui.predicted.textContent = formatNames(labels);
    ui.comparison.textContent = match ? 'CORRECT' : 'INCORRECT';

    ui.comparison.classList.toggle('correct', match);
    ui.comparison.classList.toggle('incorrect', !match);

    ui.outcome.hidden = false;
    setState('result');
  }

  async function json(url, options) {
    const response = await fetch(url, options);
    const data = await response.json();

    if (!response.ok) {
      throw Error(data.error || `Request failed (${response.status})`);
    }

    return data;
  }

  // Draw the actual amplitude envelope supplied by Flask.
  // The trace progressively lights up during playback.
  function drawWaveform() {
    const canvas = ui.canvas;
    const box = canvas.getBoundingClientRect();

    if (box.width < 2 || box.height < 2) return;

    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(box.width * pixelRatio);
    const height = Math.round(box.height * pixelRatio);

    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);

    const mid = height / 2;
    const pad = height * 0.09;
    const scale = mid - pad;

    // Very subtle zero-amplitude reference line
    ctx.strokeStyle = 'rgba(124,255,180,0.14)';
    ctx.lineWidth = pixelRatio;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(width, mid);
    ctx.stroke();

    if (
      !signal ||
      !signal.min?.length ||
      !signal.max?.length
    ) return;

    const length = Math.min(
      signal.min.length,
      signal.max.length
    );

    let position = 0;

    if (currentState === 'vibration') {
      const estimated =
        serverElapsed +
        (performance.now() - syncedAt) / 1000;

      position = duration > 0
        ? Math.min(1, Math.max(0, estimated / duration))
        : 0;

    } else if (
      currentState === 'analyzing' ||
      currentState === 'result'
    ) {
      position = 1;
    }

    const render = (
      start, end, stroke, alpha, lineWidth, glow
    ) => {
      ctx.beginPath();

      for (let i = start; i < end; i++) {
        const x = (i + 0.5) * width / length;

        ctx.moveTo(
          x,
          mid - signal.max[i] * scale
        );

        ctx.lineTo(
          x,
          mid - signal.min[i] * scale
        );
      }

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth * pixelRatio;

      ctx.shadowColor = glow ? '#7cffb4' : 'transparent';
      ctx.shadowBlur = glow ? 5 * pixelRatio : 0;

      ctx.stroke();
      ctx.restore();
    };

    // Dim trace of the recording's full shape
    render(
      0, length, '#7cffb4',
      0.13, 1.0, false
    );

    // Bright trace of signal reached during playback
    const activeBins = Math.floor(position * length);

    render(
      0,
      activeBins,
      '#7cffb4',
      currentState === 'result' ? 0.58 : 0.95,
      1.3,
      true
    );

    // Current playback position
    if (
      currentState === 'vibration' &&
      activeBins < length
    ) {
      const x = position * width;
      ctx.fillStyle = 'rgba(124,255,180,0.8)';
      ctx.fillRect(
        x,
        mid - 10 * pixelRatio,
        1.5 * pixelRatio,
        20 * pixelRatio
      );
    }
  }

  function frame() {
    drawWaveform();
    animation = requestAnimationFrame(frame);
  }

  async function loadSignalFor(id) {
    const data = await json('/api/waveform', {
      cache: 'no-store'
    });

    if (
      data.signal_id !== id ||
      !data.min?.length
    ) {
      return false;
    }

    signal = data;
    signalId = id;
    duration = data.duration;

    return true;
  }

  function lockControls(locked) {
    const controls = [
      ui.singleTab,
      ui.mixedTab,
      ui.single,
      ui.a,
      ui.b,
      ui.balance,
      ui.run,
      ui.reset
    ];

    for (const element of controls) {
      element.disabled = locked;
    }
  }

  async function run() {
    if (running) return;

    clearError();

    try {
      selected = getScenario();
    } catch (exc) {
      error(exc.message);
      return;
    }

    running = true;
    const token = ++runToken;
    lockControls(true);

    ui.outcome.hidden = true;
    ui.predictions.replaceChildren();
    ui.message.textContent = '';
    ui.scores.textContent = '';
    ui.scores.hidden = true;

    signal = null;
    signalId = null;
    duration = 0;
    serverElapsed = 0;
    syncedAt = performance.now();

    try {
      await json('/api/start', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(selected)
      });

      setState('vibration');

      let shown = false;

      while (token === runToken) {
        const status = await json('/api/status', {
          cache: 'no-store'
        });

        if (status.status === 'error') {
          throw Error(status.error || 'The test failed.');
        }

        if (status.status === 'vibration') {
          setState('vibration');

          serverElapsed = status.playback_elapsed || 0;
          syncedAt = performance.now();

        } else if (status.status === 'analyzing') {
          setState('analyzing');

        } else if (status.status === 'result') {
          if (!shown) {
            showResult(status.result);
            shown = true;
          }

          if (!status.busy) break;
        }

        if (
          status.signal_id &&
          signalId !== status.signal_id
        ) {
          await loadSignalFor(status.signal_id);
        }

        await new Promise((resolve) =>
          setTimeout(resolve, 120)
        );
      }

    } catch (exc) {
      setState('ready');
      error(exc.message);

    } finally {
      running = false;
      lockControls(false);
    }
  }

  function reset() {
    if (running) return;

    ++runToken;

    signal = null;
    signalId = null;
    duration = 0;
    serverElapsed = 0;

    ui.outcome.hidden = true;
    ui.predictions.replaceChildren();
    ui.message.textContent = '';
    ui.scores.textContent = '';
    ui.scores.hidden = true;

    clearError();
    setState('ready');
  }

  // BUTTONS AND INPUTS
  ui.singleTab.addEventListener(
    'click',
    () => setMode('single')
  );

  ui.mixedTab.addEventListener(
    'click',
    () => setMode('mixed')
  );

  ui.balance.addEventListener(
    'input',
    updateBalance
  );

  ui.run.addEventListener('click', run);
  ui.reset.addEventListener('click', reset);

  // STARTUP
  updateBalance();
  setMode('single');
  setState('ready');

  ui.outcome.hidden = true;
  ui.device.textContent = 'OUTPUT: AUTO / MAC FALLBACK';

  frame();

  console.log(
    'ECHO instrument ready; WAV waveform connection enabled.'
  );
});
