import "./globals.css";

export const metadata = {
  title: "Crypto Market-Making Simulator",
  description: "Avellaneda-Stoikov + tabular Q-learning quoting bench",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
