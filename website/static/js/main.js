 

(() => {
  'use strict';
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const root = document.documentElement;
  const clamp = (x) => Math.min(1, Math.max(0, x));
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };

   
  const hero = document.querySelector('.hero');
  const pin = hero.querySelector('.hero-pin');
  const box = hero.querySelector('.stage-box');
  const stages = [...hero.querySelectorAll('.stage')];
  const endEl = document.querySelector('.ending');
  const endBox = endEl.querySelector('.end-box');
  const endStage = endEl.querySelector('.stage');
  const endCanvas = endEl.querySelector('.end-gl');
  const endWall = endEl.querySelector('.end-wall');
  const dedication = endEl.querySelector('.dedication');
  const over = hero.querySelector('.stage.over');
  const canvas = hero.querySelector('.hero-gl');
  const sub = hero.querySelector('.hero-sub');
  const wall = hero.querySelector('.wall');
  const meta = hero.querySelector('.hero-meta');
  const metaIn = hero.querySelector('.meta-in');
  const cue = hero.querySelector('.scroll-cue');
  const wallCap = hero.querySelector('.wall-caption');
  const nav = document.querySelector('.topnav');
  const SW = 1920, SH = 1080;
  let gl = null;
  try { gl = new window.LoopEngineHero(canvas); } catch (e) { console.warn('title page drawn as a picture:', e.message); }
  if (!gl) root.classList.add('no-gl');
  const still = !gl || reduce;   
  root.classList.toggle('still', still);
  let endGl = null;   
  let compact = false;

  function layout() {
    const vw = innerWidth, vh = innerHeight;
    compact = still || vw / vh < 1.15 || vw < 760;
    root.classList.toggle('compact', compact);
    let s, ty;
    if (compact) {   
      s = vw / 1500;
      ty = -200 * s;
      box.style.setProperty('--crop-h', `${560 * s}px`);
    } else {         
      s = Math.min(Math.max(vw / SW, vh / SH), vw / 1500);
      ty = (vh - SH * s) / 2;
    }
    const tx = (vw - SW * s) / 2;
    stages.forEach((st) => { st.style.transform = `translate(${tx}px, ${ty}px) scale(${s})`; });
    pin.style.setProperty('--s', s);
    pin.style.setProperty('--ty', `${ty}px`);
    meta.style.setProperty('--k', 1);
    if (!compact) {   
      for (let k = 1; k > 0.69; k -= 0.05) {
        meta.style.setProperty('--k', k.toFixed(2));
        if (meta.offsetTop + meta.offsetHeight <= vh - 28) break;
      }
      cue.hidden = meta.offsetTop + meta.offsetHeight > vh - 76;
    }
    if (gl) sizeCanvas(gl, box, s, tx, ty);
     
    const ety = compact ? -250 * s : ty;
    endBox.style.setProperty('--end-h', `${750 * s}px`);
    endStage.style.transform = `translate(${tx}px, ${ety}px) scale(${s})`;
    endEl.style.setProperty('--s', s);
    endEl.style.setProperty('--ty', `${ety}px`);
    endLayout = { s, tx, ty: ety };
    if (endGl) sizeCanvas(endGl, endBox, s, tx, ety);
    kick();
    endKick();
  }
  let endLayout = null;
  function sizeCanvas(renderer, el, s, tx, ty) {   
    const cw = el.clientWidth, ch = el.clientHeight;
    if (!cw || !ch) return;   
    let k = Math.min(2, window.devicePixelRatio || 1);
    if (cw * ch * k * k > 6e6) k = Math.sqrt(6e6 / (cw * ch));
    renderer.resize(Math.round(cw * k), Math.round(ch * k), s * k, tx * k, ty * k);
  }

  let t0 = 0;   
  let raf = 0, heroOn = true, wallReady = false, metaShown = false;
  const Z = (u) => Math.exp(Math.log(90) * Math.pow(u, 2.4));   
  function showMeta() {
    if (metaShown) return;
    metaShown = true;
    metaIn.classList.add('in');
    cue.classList.add('in');
  }
  function loadWall() {
    if (wallReady) return;
    wallReady = true;
    wall.preload = 'auto';
    wall.load();
  }
  function tick(now) {
    raf = 0;
    if (!t0) t0 = now;
    const t = still ? 4.0 : (now - t0) / 1000;
    if (t > 3.0) sub.classList.add('in');
    if (t > 3.4) showMeta();
    const r = hero.getBoundingClientRect();
    nav.classList.toggle('show', r.bottom < 80);
    const p = compact ? 0 : clamp(-r.top / (hero.offsetHeight - innerHeight));
    meta.style.opacity = 1 - smooth(0.0, 0.05, p);
    over.style.setProperty('--fade', 1 - smooth(0.03, 0.09, p));
    cue.style.visibility = p > 0.01 ? 'hidden' : '';
    wallCap.style.opacity = smooth(0.72, 0.84, p);
    const peek = smooth(0.03, 0.11, p);
    const u = clamp((p - 0.12) / 0.46);
    if (!compact) {
      if (t > 2.5 || p > 0) loadWall();
      if (peek > 0.001) { if (wall.paused) { const q = wall.play(); if (q && q.catch) q.catch(() => {}); } }
      else if (!wall.paused) wall.pause();
      wall.style.transform = `scale(${1 + 0.25 * (1 - smooth(0.12, 0.72, p))})`;
    }
    if (gl) gl.render(t, Z(u), peek);
    if (!still && heroOn && !document.hidden) raf = requestAnimationFrame(tick);
  }
  function kick() { if (!raf) raf = requestAnimationFrame(tick); }
  if (still) { sub.classList.add('in'); showMeta(); }
  new IntersectionObserver((es) => es.forEach((e) => { heroOn = e.isIntersecting; if (heroOn) kick(); }), { threshold: 0 }).observe(hero);
  document.addEventListener('visibilitychange', kick);
  addEventListener('scroll', kick, { passive: true });
  addEventListener('resize', layout);
  addEventListener('load', layout);
  layout();
  requestAnimationFrame(layout);
  document.querySelectorAll('a.btn.soon').forEach((a) => a.addEventListener('click', (e) => e.preventDefault()));

   
  const burger = nav.querySelector('.burger');
  const closeMenu = () => { nav.classList.remove('is-open'); burger.setAttribute('aria-expanded', 'false'); };
  burger.addEventListener('click', () => burger.setAttribute('aria-expanded', nav.classList.toggle('is-open') ? 'true' : 'false'));
  const navLinks = [...nav.querySelectorAll('.links a')];
  const linkOf = {};
  navLinks.forEach((a) => { linkOf[a.getAttribute('href').slice(1)] = a; a.addEventListener('click', closeMenu); });
  linkOf.franka = linkOf['real-world'];   
  const spy = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) navLinks.forEach((a) => a.classList.toggle('is-current', a === linkOf[e.target.id]));
  }), { rootMargin: '-45% 0px -50% 0px' });   
  Object.keys(linkOf).forEach((id) => { const el = document.getElementById(id); if (el) spy.observe(el); });

   
  const revealObs = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add('in'); revealObs.unobserve(e.target); }
  }), { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
  document.querySelectorAll('.reveal').forEach((el) => (reduce ? el.classList.add('in') : revealObs.observe(el)));

   

  const C = window.LOOPENGINE_CARDS || {};
  const HOLD = window.LOOPENGINE_CARD_HOLD || 1.0;
  const PI = '<span class="pi">π<sub>0.5</sub></span>';
  const ICON = {
    play: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 1.2v9.6L10.6 6z" fill="currentColor"/></svg>',
    S: '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 6.3 5 8.7l4.6-5"/></svg>',
    F: '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M3.2 3.2l5.6 5.6M8.8 3.2l-5.6 5.6"/></svg>',
  };
  const TASKS = ['Nest Dolls', 'Fold Towel', 'Sort Dolls', 'Put Balls'];
  const PIPER = [   
    ['piper_pi05_std', `${PI} · Standard placements`, PI],
    ['piper_pi05_ood', `${PI} · Out-of-distribution placements`, PI],
    ['piper_longwam', 'Long-WAM · Standard placements', 'Long-WAM'],
    ['piper_multi', `Multitask ${PI} · Out-of-distribution placements`, `Multitask ${PI}`],
  ];
  const FRANKA = [['franka_a', 0, 'Unload Toaster'], ['franka_a', 1, 'Insert Tube'], ['franka_b', 0, 'Transfer Test Tubes'],
    ['franka_b', 1, 'Wipe Whiteboard']];
  const METHODS = ['SFT Policy', 'DAgger', 'RL Token', 'Q-Planning', 'LoopEngine'];
  const pct = (c, d) => `${c.rate.toFixed(d)}%`;
  const items = [];
  PIPER.forEach(([g, cond, base]) => {
    if (!C[g]) return;
    TASKS.forEach((task, k) => items.push({ gallery: 'piper', group: g, cond, title: task, decimals: 0, speed: 4,
      trials: '20 trials', ours: C[g].rows[1][k], others: [[base, C[g].rows[0][k]]], oursName: `${base} + LoopEngine` }));
  });
  FRANKA.forEach(([g, row, task]) => {
    if (!C[g]) return;
    const cells = C[g].rows[row];
    items.push({ gallery: 'franka', group: 'franka', cond: 'Franka', title: task, decimals: 1, speed: 3, square: true,
      trials: '150 trials', ours: cells[4], others: METHODS.slice(0, 4).map((m, k) => [m, cells[k]]), oursName: 'LoopEngine' });
  });
  const hoverable = !reduce && matchMedia('(hover: hover) and (pointer: fine)').matches;
  const playV = (v) => { const q = v.play(); if (q && q.catch) q.catch(() => {}); };

  function tileHtml(it, i) {
    const before = it.others[0][1];
    return `<button class="tile" type="button" data-i="${i}" data-group="${it.group}" aria-label="Play ${it.title}, ` +
      `${pct(before, it.decimals)} before and ${pct(it.ours, it.decimals)} after LoopEngine">` +
      `<img class="tile-img" src="${it.ours.poster}" alt="" loading="lazy">` +
      (hoverable ? `<video class="tile-video" muted loop playsinline preload="none" data-src="${it.ours.src}"></video>` : '') +
      '<span class="tile-shade"></span><span class="tile-mark">LoopEngine</span>' +
      `<span class="tile-rate${it.decimals ? ' long' : ''}">${pct(before, it.decimals)} → ${pct(it.ours, it.decimals)}</span>` +
      `<span class="tile-play">${ICON.play}Play Video</span>` +
      `<span class="tile-title">${it.title}</span><span class="tile-bar"><i></i></span></button>`;
  }
  const galleries = { piper: document.getElementById('piper-gallery'), franka: document.getElementById('franka-gallery') };
  Object.entries(galleries).forEach(([name, el]) => {
    if (el) el.innerHTML = items.map((it, i) => (it.gallery === name ? tileHtml(it, i) : '')).join('');
  });
  const tiles = [...document.querySelectorAll('.tile')];
  const showGroup = (g) => tiles.forEach((t) => { if (t.closest('#piper-gallery')) t.hidden = t.dataset.group !== g; });
  showGroup('piper_pi05_std');
  document.querySelectorAll('.seg[data-gallery]').forEach((seg) => {
    seg.addEventListener('click', (e) => {
      const b = e.target.closest('button[data-tab]');
      if (!b) return;
      seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
      showGroup(b.dataset.tab);
    });
  });

   
  if (hoverable) tiles.forEach((tile) => {
    const v = tile.querySelector('.tile-video'), bar = tile.querySelector('.tile-bar i');
    let raf = 0;
    const step = () => { if (v.duration) bar.style.width = `${100 * v.currentTime / v.duration}%`; raf = requestAnimationFrame(step); };
    v.addEventListener('playing', () => { if (tile.matches(':hover')) tile.classList.add('is-previewing'); });
    tile.addEventListener('mouseenter', () => {
      if (!v.src) v.src = v.dataset.src;
      v.currentTime = 0;
      playV(v);
      cancelAnimationFrame(raf);
      step();
    });
    tile.addEventListener('mouseleave', () => {
      v.pause(); tile.classList.remove('is-previewing'); cancelAnimationFrame(raf); bar.style.width = '0';
    });
  });

   
  const player = document.getElementById('player'), grid = document.getElementById('player-grid');
  let current = 0;
  function clip(c, label, ours, it) {
    return `<figure class="pv${ours ? ' is-ours' : ''}${it.square ? ' sq' : ''}"><div class="pv-frame" data-end="${c.duration - HOLD}">` +
      `<video muted loop playsinline preload="auto" poster="${c.poster}" src="${c.src}"></video>` +
      `<span class="outcome ${c.outcome}">${ICON[c.outcome]}${c.outcome === 'S' ? 'Success' : 'Failure'}</span></div>` +
      `<figcaption><b>${label}</b><span>${pct(c, it.decimals)} success${it.others.length > 1 ? '' : ` over ${it.trials}`}</span></figcaption></figure>`;
  }
  function stop() {
    grid.querySelectorAll('video').forEach((v) => { v.pause(); v.removeAttribute('src'); v.load(); });
    grid.innerHTML = '';
  }
  function show(i) {
    const it = items[i];
    stop();
    current = i;
    document.getElementById('player-cond').innerHTML = it.gallery === 'piper' ? `AgileX PiPER · ${it.cond}` : 'Franka';
    document.getElementById('player-title').textContent = it.title;
    document.getElementById('player-note').textContent = (it.others.length === 1 ? 'Both rollouts' :
      'Success rates are over 150 trials (three seeds). All five rollouts') + ` start together at ${it.speed}× speed. ` +
      'Click a video to pause.';
    grid.classList.toggle('five', it.others.length > 1);
    grid.style.setProperty('--n', it.others.length + 1);
    grid.innerHTML = it.others.map(([name, c]) => clip(c, name, false, it)).join('') + clip(it.ours, it.oursName, true, it);
    const vids = [...grid.querySelectorAll('video')];
    vids.forEach((v) => {
      const frame = v.parentNode, end = parseFloat(frame.dataset.end);
      v.addEventListener('timeupdate', () => frame.classList.toggle('is-ended', v.currentTime >= end - 0.05));
      v.addEventListener('click', () => {
        const resume = vids[vids.length - 1].paused;
        vids.forEach((x) => { if (resume) playV(x); else x.pause(); });
      });
      playV(v);
    });
  }
  function open(i) {
    player.hidden = false;
    document.body.style.overflow = 'hidden';
    show(i);
    player.querySelector('.close').focus();
  }
  function close() {
    if (player.hidden) return;
    stop();
    player.hidden = true;
    document.body.style.overflow = '';
    const it = items[current];
    if (it.gallery === 'piper') {
      const seg = document.querySelector('.seg[data-gallery="piper"]');
      seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-selected', String(x.dataset.tab === it.group)));
      showGroup(it.group);
    }
    tiles.find((t) => +t.dataset.i === current).focus();
  }
   
  const stepBy = (d) => {
    const same = items.map((x, k) => k).filter((k) => items[k].gallery === items[current].gallery);
    show(same[(same.indexOf(current) + d + same.length) % same.length]);
  };
  tiles.forEach((t) => t.addEventListener('click', () => open(+t.dataset.i)));
  player.addEventListener('click', (e) => {
    if (e.target === player) { close(); return; }
    const b = e.target.closest('.nav-btn');
    if (!b) return;
    if (b.classList.contains('close')) close(); else stepBy(+b.dataset.step);
  });
  document.addEventListener('keydown', (e) => {
    if (player.hidden) return;
    if (e.key === 'Escape') close();
    else if (e.key === 'ArrowRight') stepBy(1);
    else if (e.key === 'ArrowLeft') stepBy(-1);
  });

   
  let endT0 = 0, endRaf = 0, endOn = false;
  const ZOUT = (u) => Math.exp(Math.log(90) * Math.pow(1 - u, 2.4));
  function endTick(now) {
    endRaf = 0;
    if (!endGl) return;
    if (!endT0) endT0 = now;
    const t = still ? 12.0 : (now - endT0) / 1000;
    const q = compact ? 1 : clamp(-endEl.getBoundingClientRect().top / (endEl.offsetHeight - innerHeight));
    const u = clamp((q - 0.05) / 0.55);
    const open = 1 - smooth(0.62, 0.8, q);
    const ded = smooth(0.7, 0.88, q);   
    dedication.style.opacity = ded;
    dedication.style.transform = ded < 1 ? `translateY(${(1 - ded) * 14}px)` : '';
    if (!compact) {
      if (open > 0.001) { if (endWall.paused) { endWall.preload = 'auto'; const p = endWall.play(); if (p && p.catch) p.catch(() => {}); } }
      else if (!endWall.paused) endWall.pause();
      endWall.style.transform = `scale(${1 + 0.25 * smooth(0, 1, u)})`;
    }
    endGl.render(t, ZOUT(u), compact ? 0 : open);
    if (!still && endOn && !document.hidden) endRaf = requestAnimationFrame(endTick);
  }
  function endKick() { if (endGl && !endRaf) endRaf = requestAnimationFrame(endTick); }
  if (gl && !reduce) {
    new IntersectionObserver((es) => es.forEach((e) => {
      if (e.isIntersecting && !endGl) {
        try { endGl = new window.LoopEngineEnd(endCanvas); } catch (err) { endEl.classList.add('no-gl'); return; }
        dedication.style.opacity = 0;   
        sizeCanvas(endGl, endBox, endLayout.s, endLayout.tx, endLayout.ty);
      }
    }), { rootMargin: '100% 0px' }).observe(endEl);
    new IntersectionObserver((es) => es.forEach((e) => { endOn = e.isIntersecting; if (endOn) endKick(); }), { threshold: 0 }).observe(endEl);
    addEventListener('scroll', endKick, { passive: true });
    document.addEventListener('visibilitychange', endKick);
  }

   
  const bib = document.querySelector('.bib');
  if (bib) bib.querySelector('.copy').addEventListener('click', async (e) => {
    const code = bib.querySelector('code');
    try {
      await navigator.clipboard.writeText(code.innerText);
    } catch (err) {
      const range = document.createRange();
      range.selectNodeContents(code);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      document.execCommand('copy');
    }
    e.target.textContent = 'Copied';
    e.target.classList.add('done');
    setTimeout(() => { e.target.textContent = 'Copy'; e.target.classList.remove('done'); }, 1600);
  });

  // Live upvote count from the Hugging Face paper page, shown once the paper has votes
  const hfPaper = document.querySelector('.btn.hf-paper')
  if (hfPaper) fetch('https://huggingface.co/api/papers/2612.06147')
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      if (!d || !(d.upvotes > 0)) return
      const n = hfPaper.querySelector('.upvotes')
      n.textContent = '▲ ' + d.upvotes
      n.hidden = false
    })
    .catch(() => {})
})();
