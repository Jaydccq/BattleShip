import type { NextConfig } from "next";

const hasExternalApiUrl = Boolean(process.env.NEXT_PUBLIC_API_URL?.trim());

const nextConfig: NextConfig = {
  reactCompiler: true,
  async rewrites() {
    if (process.env.NODE_ENV !== "development" || hasExternalApiUrl) {
      return [];
    }

    return [
      {
        source: "/api/:path*",
        destination: "http://localhost:8080/api/:path*",
      },
    ];
  },
};

export default nextConfig;
