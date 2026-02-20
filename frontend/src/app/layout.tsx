import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "BATTLESHIP // TACTICAL COMMAND",
  description: "Naval warfare tactical command terminal",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="crt-overlay antialiased">
        {children}
      </body>
    </html>
  );
}
