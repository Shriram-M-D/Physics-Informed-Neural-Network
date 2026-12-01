/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "var(--ink)",
        muted: "var(--muted)",
        panel: "var(--panel)",
        panel2: "var(--panel2)",
        line: "var(--line)",
        accent: "var(--accent)",
        accent2: "var(--accent2)",
        warn: "var(--warn)",
        danger: "var(--danger)",
        ok: "var(--ok)",
        bg: "var(--bg)",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
