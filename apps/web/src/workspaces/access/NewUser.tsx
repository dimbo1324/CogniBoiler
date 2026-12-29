// The form of a new account, in a dialog.

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";

import { createUser } from "@/api/endpoints";
import { GATEWAY_LIMITS } from "@/api/limits";
import { queryKeys } from "@/api/queryKeys";
import type { Role } from "@/api/types";
import { ROLES } from "@/session/roles";
import { notify } from "@/store/notices";
import { Button } from "@/ui/Button";
import { TitledLayer } from "@/ui/Dialog";
import { Field, Select, TextInput } from "@/ui/Field";
import { NewUserIcon } from "@/ui/icons";
import { ErrorOf } from "@/ui/Note";

export function NewUser({ onClose }: { onClose: () => void }) {
  const queryClient = useQueryClient();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<Role>("viewer");
  const create = useMutation({
    mutationFn: () => createUser({ username: username.trim(), password, role }),
    onSuccess: (user) => {
      notify({
        tone: "ok",
        title: `Created ${user.username}`,
        text: `Role: ${user.role ?? "none"}`,
      });
      onClose();
      return queryClient.invalidateQueries({ queryKey: queryKeys.users.all });
    },
  });
  const valid =
    GATEWAY_LIMITS.usernamePattern.test(username.trim()) &&
    password.length >= GATEWAY_LIMITS.passwordMinLength;
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    create.mutate();
  };
  return (
    <TitledLayer title="New user" className="w-[min(26rem,92vw)]" onClose={onClose}>
      <form className="flex flex-col gap-3" onSubmit={submit} aria-label="Create a user">
        <Field label="Username" hint="3 to 64 letters, digits, dots, dashes or underscores">
          <TextInput
            data-first
            value={username}
            autoComplete="off"
            onChange={(event) => {
              setUsername(event.target.value);
            }}
          />
        </Field>
        <Field
          label="Initial password"
          hint={`at least ${String(GATEWAY_LIMITS.passwordMinLength)} characters`}
        >
          <TextInput
            type="password"
            autoComplete="new-password"
            value={password}
            onChange={(event) => {
              setPassword(event.target.value);
            }}
          />
        </Field>
        <Field label="Role">
          <Select
            value={role}
            onChange={(event) => {
              setRole(event.target.value as Role);
            }}
          >
            {ROLES.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </Select>
        </Field>
        {create.error && <ErrorOf error={create.error} />}
        <Button
          type="submit"
          weight="primary"
          glyph={NewUserIcon}
          className="self-end"
          disabled={!valid || create.isPending}
        >
          Create
        </Button>
      </form>
    </TitledLayer>
  );
}
