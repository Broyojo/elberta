(function () {
  // tabs
  var tabs = document.querySelectorAll('.tab');
  tabs.forEach(function (t) {
    t.addEventListener('click', function () {
      tabs.forEach(function (o) {
        o.setAttribute('aria-selected', o === t ? 'true' : 'false');
        var p = document.getElementById('p-' + o.dataset.k);
        if (p) p.hidden = o !== t;
      });
      try { localStorage.setItem('edgesoc-tab', t.dataset.k); } catch (e) {}
    });
  });
  try {
    var saved = localStorage.getItem('edgesoc-tab');
    var b = saved && document.getElementById('tab-' + saved);
    if (b) b.click();
  } catch (e) {}
  // tooltips: data-tip uses '|' as line separator; first line bold
  var tip = document.getElementById('tip');
  function show(e) {
    var s = e.target.getAttribute('data-tip');
    if (!s) return;
    var parts = s.split('|');
    tip.innerHTML = '';
    parts.forEach(function (p, i) {
      var d = document.createElement('div');
      if (i === 0) { var bb = document.createElement('b'); bb.textContent = p; d.appendChild(bb); } else d.textContent = p;
      tip.appendChild(d);
    });
    tip.hidden = false;
    move(e);
  }
  function move(e) {
    var x = e.clientX + 14, y = e.clientY + 14;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    if (x + w > window.innerWidth - 8) x = e.clientX - w - 14;
    if (y + h > window.innerHeight - 8) y = e.clientY - h - 14;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  document.querySelectorAll('[data-tip]').forEach(function (el) {
    el.addEventListener('mouseenter', show);
    el.addEventListener('mousemove', move);
    el.addEventListener('mouseleave', function () { tip.hidden = true; });
  });
})();
