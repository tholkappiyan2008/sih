import type { Config } from 'tailwindcss'

const config: Config = {
  content: [
    './app/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        lunar: {
          50: '#f0f1f5',
          100: '#d8dbe6',
          200: '#b1b7cd',
          300: '#8a93b4',
          400: '#636f9b',
          500: '#4a5580',
          600: '#3a4266',
          700: '#2a304d',
          800: '#1a1e33',
          900: '#0d101a',
          950: '#060810',
        },
        crater: {
          DEFAULT: '#2d3748',
          light: '#4a5568',
          dark: '#1a202c',
        },
        moonlight: {
          DEFAULT: '#e2e8f0',
          warm: '#f7fafc',
          cool: '#cbd5e0',
        },
        accent: {
          green: '#48bb78',
          red: '#fc8181',
          blue: '#63b3ed',
          yellow: '#ecc94b',
          purple: '#b794f4',
        }
      },
      fontFamily: {
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'scan': 'scan 2s ease-in-out infinite',
      },
      keyframes: {
        scan: {
          '0%, 100%': { opacity: '0.4' },
          '50%': { opacity: '1' },
        }
      }
    },
  },
  plugins: [],
}
export default config
