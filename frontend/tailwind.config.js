/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        earth: {
          bg: 'var(--bg)', panel: 'var(--panel)', panel2: 'var(--panel2)',
          border: 'var(--border)', text: 'var(--text)', muted: 'var(--muted)',
          risk: 'var(--risk)', critical: 'var(--critical)', healthy: 'var(--healthy)',
        },
      },
      fontFamily: {
        sans: ['Manrope', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'monospace'],
      },
    },
  },
  plugins: [],
}
