(function () {
  'use strict';

  // Wire "Try It on Your Own Gene" tabbed panels
  document.querySelectorAll('.tp-tabs').forEach(function (tabBar) {
    var box = tabBar.closest('.widget-box');
    if (!box) return;
    tabBar.querySelectorAll('.tp-tab').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var target = btn.getAttribute('data-tab');
        tabBar.querySelectorAll('.tp-tab').forEach(function (t) {
          var isOn = t === btn;
          t.classList.toggle('active', isOn);
          t.setAttribute('aria-selected', isOn ? 'true' : 'false');
        });
        box.querySelectorAll('.tp-panel').forEach(function (p) {
          p.classList.toggle('active', p.getAttribute('data-panel') === target);
        });
      });
    });
  });

  // Wire copy-to-clipboard buttons
  document.querySelectorAll('[data-copy-target]').forEach(function (btn) {
    btn.addEventListener('click', async function () {
      var id = btn.getAttribute('data-copy-target');
      var el = id ? document.getElementById(id) : null;
      if (!el) return;
      var txt = el.textContent.trim();
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(txt);
        }
      } catch (_) {}
      var orig = btn.textContent;
      btn.textContent = 'Copied!';
      btn.classList.add('copied');
      setTimeout(function () {
        btn.textContent = orig;
        btn.classList.remove('copied');
      }, 1400);
    });
  });
})();
