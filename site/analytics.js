/* GA4 measurement for page views and a small allowlist of project-link events. */
(() => {
  const measurementId = "G-1SX2S8FHMC";
  const productionOrigin = "https://zachshallbetter.github.io";
  const allowedEvents = new Set([
    "installation_guide_click",
    "support_matrix_click",
    "gpu_catalog_click",
    "project_repository_click",
    "evidence_page_click",
    "discovery_page_click",
    "release_page_click",
    "project_background_click",
    "feature_page_click",
    "architecture_page_click",
    "hardware_page_click",
    "get_started_page_click",
    "author_website_click",
    "author_github_profile_click",
    "author_linkedin_profile_click",
    "external_reference_click",
  ]);

  if (!/^G-[A-Z0-9]+$/.test(measurementId)) return;
  if (location.origin !== productionOrigin || !location.pathname.startsWith("/cuda-compatibility/")) return;

  window.dataLayer = window.dataLayer || [];
  window.gtag = function gtag() { window.dataLayer.push(arguments); };
  window.gtag("js", new Date());
  let referrerOrigin = "";
  try {
    const referrer = new URL(document.referrer);
    if (referrer.protocol === "http:" || referrer.protocol === "https:") referrerOrigin = referrer.origin;
  } catch {
    referrerOrigin = "";
  }
  window.gtag("config", measurementId, {
    send_page_view: false,
    allow_google_signals: false,
    allow_ad_personalization_signals: false,
    url_passthrough: false,
    page_location: `${location.origin}${location.pathname}`,
    page_referrer: referrerOrigin,
    page_title: document.title,
  });
  const tag = document.createElement("script");
  tag.async = true;
  tag.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`;
  document.head.append(tag);
  window.gtag("event", "page_view", {
    page_location: `${location.origin}${location.pathname}`,
    page_path: location.pathname,
    page_referrer: referrerOrigin,
    page_title: document.title,
  });

  const classifyLink = (link) => {
    const url = new URL(link.href, location.href);
    const path = url.pathname.toLowerCase().replace(/\/$/, "");
    if (url.hostname === "github.com" && path === "/zachshallbetter/cuda-compatibility") return "project_repository_click";
    if (path.endsWith("/project-background.html")) return "project_background_click";
    if (url.hostname === "zachshallbetter.com" || url.hostname === "www.zachshallbetter.com") return "author_website_click";
    if (url.hostname === "github.com" && path === "/zachshallbetter") return "author_github_profile_click";
    if (url.hostname === "linkedin.com" && path === "/in/zachshallbetter") return "author_linkedin_profile_click";
    if (path.endsWith("/getting-started.html")) return "installation_guide_click";
    if (path.endsWith("/features.html")) return "feature_page_click";
    if (path.endsWith("/how-it-works.html")) return "architecture_page_click";
    if (path.endsWith("/hardware.html")) return "hardware_page_click";
    if (path.endsWith("/get-started.html")) return "get_started_page_click";
    if (path.endsWith("/compatibility.html")) return "support_matrix_click";
    if (path.endsWith("/gpu-catalog.html")) return "gpu_catalog_click";
    if (path.endsWith("/research.html")) return "evidence_page_click";
    if (path.endsWith("/discovery.html")) return "discovery_page_click";
    if (path.endsWith("/releases.html")) return "release_page_click";
    if (url.origin !== location.origin && url.protocol.startsWith("http")) return "external_reference_click";
    return null;
  };

  document.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target : event.target.parentElement;
    const link = target?.closest("a[href]");
    if (!link) return;
    const name = classifyLink(link);
    if (!allowedEvents.has(name)) return;
    const url = new URL(link.href, location.href);
    window.gtag("event", name, {
      page_path: location.pathname,
      ...(url.origin !== location.origin ? { link_domain: url.hostname } : {}),
    });
  });
})();
