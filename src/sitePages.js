/* The site's pages, in navigation order: id, name and file. The navigation,
   the router, the window titles and the sitemap (vite.config.js) read them
   from here. simulate.html is not a page any more: it redirects to a
   deployment's Serving run view on Models (see its own file). */
export const PAGES = [
  { id: "overview", name: "Overview", file: "" },
  { id: "features", name: "Features", file: "features.html" },
  { id: "architecture", name: "Architecture", file: "architecture.html" },
  { id: "models", name: "Models", file: "models.html" },
  { id: "kernels", name: "Kernels", file: "kernels.html" },
  { id: "blog", name: "Blog", file: "blog.html" },
];
