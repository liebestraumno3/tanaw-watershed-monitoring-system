/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./src/**/*.{html,ts}"],
  theme: {
    extend: {
      colors: {
        canopy: '#1B4332',
        moss: '#52796F',
        'basin-navy': '#1B263B',
        'watch-amber': '#D9A441',
        'alert-terracotta': '#B3451E',
        mist: '#F2F4EF',
        ink: '#1C2321',
      },
      fontFamily: {
        display: ['Public Sans', 'sans-serif'],
        body: ['Inter', 'sans-serif'],
        mono: ['IBM Plex Mono', 'monospace'],
      },
      borderRadius: {
        card: '8px',
        badge: '4px',
      },
    },
  },
  plugins: [],
}
