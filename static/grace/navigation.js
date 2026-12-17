// Match the homepage's visible shortcuts. Services retain their own access controls.
(() => {
  const rail = document.querySelector('.gf-rail');
  if (!rail) return;
  const operations = [
    ['camera-privacy', '/cameras/'], ['door-lock', '/doors/'],
    ['network-monitor', '/monitor/'], ['audit-log', '/audit/']
  ];
  const local = rail.querySelector('[aria-current]');
  const routes = document.querySelectorAll('[data-gf-operation]');
  const home = location.origin === 'https://home.grace';
  if (home && local?.dataset.gfTool === 'unifi') {
    const current = operations.find(([, path]) => location.pathname.startsWith(path));
    if (current) local.href = current[1];
    // The direct-port portal is not mounted on the HTTPS site.
    document.querySelectorAll('[data-portal-link]').forEach(a => a.hidden = true);
  }
  if (!home) return;

  async function shortcuts() {
    const response = await fetch('/api/session', {cache: 'no-store', signal: AbortSignal.timeout(4000)});
    if (!response.ok) return;
    const {widgets} = await response.json();
    if (!Array.isArray(widgets)) return;
    const allowed = key => widgets.includes('*') || widgets.includes(key);
    const first = operations.find(([key]) => allowed(key));
    for (const link of rail.querySelectorAll('[data-gf-tool]')) {
      if (link === local) continue;
      const key = link.dataset.gfTool;
      if (key === 'unifi' && first) link.href = first[1];
      link.hidden = key === 'unifi' ? !first : !allowed(key);
    }
    for (const link of routes) {
      if (!link.hasAttribute('aria-current')) link.hidden = !allowed(link.dataset.gfOperation);
    }
  }
  shortcuts().catch(() => {}); // Keep local links if the homepage is unavailable.
})();
