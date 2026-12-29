// One account of the list, with everything that can be done about it.

import { useState } from "react";

import { resetUserPassword, revokeUserSessions, updateUser } from "@/api/endpoints";
import { GATEWAY_LIMITS } from "@/api/limits";
import type { Role, User } from "@/api/types";
import type { Ask } from "@/commands/useCommand";
import { ROLES } from "@/session/roles";
import { Badge } from "@/ui/Badge";
import { Button } from "@/ui/Button";
import { Select, TextInput } from "@/ui/Field";
import { formatDateTime } from "@/units";

const PASSWORD_MIN_LENGTH = GATEWAY_LIMITS.passwordMinLength;

/** One account: who, what they may do, and everything an administrator can do about it. */
export function UserRow({ user, self, ask }: { user: User; self: boolean; ask: Ask }) {
  // A user may have no role; nothing is chosen for them until the administrator does.
  const [role, setRole] = useState<Role | "">(user.role ?? "");
  const [password, setPassword] = useState("");
  const name = user.username;
  return (
    <li
      data-testid={`user-${name}`}
      className="flex flex-col gap-2 rounded-md border border-line bg-raised px-3 py-2.5"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold">{name}</span>
        {self && <span className="text-ink-3">(you)</span>}
        <Badge tone={user.is_active ? "ok" : "warn"}>{user.is_active ? "active" : "blocked"}</Badge>
        <span className="ml-auto text-[0.75rem] text-ink-3">
          {user.open_sessions === 1 ? "1 session" : `${String(user.open_sessions)} sessions`} · last
          sign-in {formatDateTime(user.last_login_at_ms)}
        </span>
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        <Select
          aria-label={`Role of ${name}`}
          className="w-28!"
          value={role}
          disabled={self}
          onChange={(event) => {
            setRole(event.target.value as Role | "");
          }}
        >
          {user.role === null && <option value="">no role</option>}
          {ROLES.map((item) => (
            <option key={item} value={item}>
              {item}
            </option>
          ))}
        </Select>
        {role !== "" && role !== user.role && (
          <Button
            weight="primary"
            onClick={() => {
              ask({
                title: `Make ${name} ${role === "viewer" ? "a" : "an"} ${role}`,
                body: (
                  <p>
                    They are {user.role ?? "without a role"} now. Their open sessions close at once.
                  </p>
                ),
                confirmLabel: `Make ${role}`,
                run: () => updateUser(user.id, { role }),
              });
            }}
          >
            Apply…
          </Button>
        )}
        <Button
          disabled={self}
          onClick={() => {
            const verb = user.is_active ? "Block" : "Unblock";
            ask({
              title: `${verb} ${name}`,
              body: (
                <p>
                  {user.is_active
                    ? "They cannot sign in, and their open sessions close at once."
                    : "They can sign in again."}
                </p>
              ),
              confirmLabel: verb,
              danger: user.is_active,
              run: () => updateUser(user.id, { is_active: !user.is_active }),
            });
          }}
        >
          {user.is_active ? "Block…" : "Unblock…"}
        </Button>
        <Button
          disabled={user.open_sessions === 0}
          onClick={() => {
            ask({
              title: `Sign ${name} out everywhere`,
              body: <p>Every open session of {name} closes at once.</p>,
              confirmLabel: "Sign out everywhere",
              run: () => revokeUserSessions(user.id),
            });
          }}
        >
          Sign out everywhere…
        </Button>
        <span className="flex gap-1.5">
          <TextInput
            type="password"
            className="w-36!"
            aria-label={`New password for ${name}`}
            placeholder="new password"
            autoComplete="new-password"
            value={password}
            onChange={(event) => {
              setPassword(event.target.value);
            }}
          />
          <Button
            disabled={password.length < PASSWORD_MIN_LENGTH}
            title={`At least ${String(PASSWORD_MIN_LENGTH)} characters`}
            onClick={() => {
              const chosen = password;
              ask({
                title: `Reset the password of ${name}`,
                body: <p>Their open sessions close; they sign in with the new password.</p>,
                confirmLabel: "Reset password",
                run: () => resetUserPassword(user.id, chosen),
                onDone: () => {
                  setPassword("");
                },
              });
            }}
          >
            Reset password…
          </Button>
        </span>
      </div>
    </li>
  );
}
