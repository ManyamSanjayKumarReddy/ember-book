export const metadata = { title: "Sign in" };

export default function SignIn() {
  return (
    <main className="mx-auto flex min-h-screen max-w-md flex-col justify-center px-6">
      <p className="text-sm font-medium uppercase tracking-widest text-accent">Ember · the book</p>
      <h1 className="mt-2 text-2xl font-semibold">This book is private</h1>
      <p className="mt-3 text-muted">Sign-in with GitHub is coming in the next milestone.</p>
    </main>
  );
}
