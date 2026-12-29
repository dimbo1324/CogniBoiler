// The sign-in screen, and what it says after a refusal.

import { type FormEvent, useState } from "react";

import { ApiError } from "@/api/http";
import { useSession } from "@/session/SessionProvider";
import { Button } from "@/ui/Button";
import { Field, TextInput } from "@/ui/Field";
import { Icon } from "@/ui/Icon";
import { BrandIcon, PendingIcon } from "@/ui/icons";
import { ErrorNote, InfoNote } from "@/ui/Note";

/** What to tell the operator after a refused sign-in. Never whether the account exists. */
export function signInError(error: unknown): string {
  if (!(error instanceof ApiError)) {
    return "Sign-in failed.";
  }
  switch (error.code) {
    case "auth.invalid_credentials":
      return "Invalid username or password.";
    case "auth.too_many_attempts": {
      const minutes = Math.max(1, Math.ceil((error.problem.retryAfterS ?? 60) / 60));
      return `Too many failed sign-in attempts. Try again in ${String(minutes)} min.`;
    }
    case "request.invalid":
      return "Enter a username of 3–64 characters and a password of at least 8.";
    case "network.unreachable":
      return "The gateway cannot be reached.";
    default:
      return error.problem.detail;
  }
}

export function SignIn({ notice }: { notice: string | null }) {
  const { manager } = useSession();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    manager.signIn(username.trim(), password).catch((failure: unknown) => {
      setError(signInError(failure));
      setPassword("");
      setBusy(false);
    });
  };

  return (
    <main className="deck items-center justify-center overflow-auto p-6">
      <div className="w-full max-w-sm rounded-xl border border-line bg-tile p-7">
        <h1 className="flex items-center gap-2.5 text-2xl font-semibold">
          <Icon glyph={BrandIcon} className="size-7 text-heat" />
          CogniBoiler
        </h1>
        <p className="mt-1 mb-6 text-ink-2">Operator console of a 300 MW steam unit</p>
        {notice && (
          <div className="mb-4">
            <InfoNote>{notice}</InfoNote>
          </div>
        )}
        <form onSubmit={submit} aria-label="Sign in" className="flex flex-col gap-4">
          <Field label="Username">
            <TextInput
              name="username"
              autoComplete="username"
              className="min-h-10 text-[0.9375rem]!"
              value={username}
              onChange={(event) => {
                setUsername(event.target.value);
              }}
              required
            />
          </Field>
          <Field label="Password">
            <TextInput
              name="password"
              type="password"
              autoComplete="current-password"
              className="min-h-10 text-[0.9375rem]!"
              value={password}
              onChange={(event) => {
                setPassword(event.target.value);
              }}
              required
            />
          </Field>
          {error && <ErrorNote>{error}</ErrorNote>}
          <Button
            type="submit"
            weight="primary"
            className="min-h-10"
            disabled={busy}
            glyph={busy ? PendingIcon : undefined}
            spin={busy}
          >
            {busy ? "Signing in…" : "Sign in"}
          </Button>
        </form>
      </div>
    </main>
  );
}
