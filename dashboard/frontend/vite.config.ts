import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8010", changeOrigin: true },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    chunkSizeWarningLimit: 2000,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return;
          if (id.includes("echarts") || id.includes("zrender")) return "echarts";
          if (id.includes("maplibre") || id.includes("supercluster") || id.includes("geojson-vt") || id.includes("vt-pbf"))
            return "maplibre";
          if (id.includes("@react-three") || id.includes("/three/") || id.includes("three-stdlib"))
            return "three";
          if (id.includes("react") || id.includes("scheduler")) return "react";
        },
      },
    },
  },
});
