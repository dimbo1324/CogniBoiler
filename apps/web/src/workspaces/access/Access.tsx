// Who may do what, beside who did what: the accounts and the audit log.

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { fetchUsers } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import { useCommand } from "@/commands/useCommand";
import { WorkspaceHead } from "@/deck/WorkspaceHead";
import { useUser } from "@/session/SessionProvider";
import { SplitPane } from "@/split/SplitPane";
import { Badge } from "@/ui/Badge";
import { Button } from "@/ui/Button";
import { Frame } from "@/ui/Frame";
import { NewUserIcon, UsersIcon } from "@/ui/icons";
import { ErrorOf } from "@/ui/Note";
import { Pager } from "@/ui/Pager";
import { AuditLog } from "./AuditLog";
import { NewUser } from "./NewUser";
import { UserRow } from "./UserRow";

const PAGE = 50;
const LEAST_PANE_PX = 400;

function Users() {
  const me = useUser();
  const [offset, setOffset] = useState(0);
  const [adding, setAdding] = useState(false);
  const users = useQuery({
    queryKey: queryKeys.users.page(offset),
    queryFn: ({ signal }) => fetchUsers(PAGE, offset, signal),
  });
  const { ask, dialog } = useCommand(queryKeys.users.all);
  return (
    <>
      <Frame
        title="Users"
        glyph={UsersIcon}
        badge={users.data && <Badge>{users.data.total}</Badge>}
        actions={
          <Button
            small
            glyph={NewUserIcon}
            onClick={() => {
              setAdding(true);
            }}
          >
            New user…
          </Button>
        }
      >
        {users.isError && <ErrorOf error={users.error} />}
        <ul className="rows">
          {users.data?.items.map((user) => (
            <UserRow
              // A changed role or state starts the row's own fields afresh.
              key={`${String(user.id)}:${user.role ?? ""}:${String(user.is_active)}`}
              user={user}
              self={user.username === me.username}
              ask={ask}
            />
          ))}
        </ul>
        <Pager offset={offset} limit={PAGE} total={users.data?.total ?? 0} onChange={setOffset} />
      </Frame>
      {dialog}
      {adding && (
        <NewUser
          onClose={() => {
            setAdding(false);
          }}
        />
      )}
    </>
  );
}

export function Access() {
  return (
    <>
      <WorkspaceHead />
      <SplitPane
        id="access"
        least={LEAST_PANE_PX}
        share={0.42}
        first={{ name: "Users", content: <Users /> }}
        second={{ name: "Audit log", content: <AuditLog /> }}
      />
    </>
  );
}
