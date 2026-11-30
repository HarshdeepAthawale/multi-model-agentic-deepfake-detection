/** @type {import('next').NextConfig} */
const nextConfig = {
  typescript: {
    ignoreBuildErrors: true,
  },
  images: {
    unoptimized: true,
  },
  // 'standalone' is for Docker only; Cloudflare Pages handles its own output
  experimental: {
    turbo: {
      root: '.',
    },
  },
}

export default nextConfig
