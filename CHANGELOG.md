# Changelog

Each release is published as a GitHub release with its section of this file as the notes; see the
repository's **Releases** page. Commits on `main` follow `type: what and why`, so `git log` is the
detailed history between releases.

## 1.0.0

The first complete version: a 300 MW gas-fired steam unit that is simulated, controlled, watched and
operated on one computer.

- **Plant.** A drum boiler, superheater, turbine and condenser on energy and mass balances with
  IAPWS-97 steam. Six scenarios, six kinds of fault, instruments that scatter like real ones. Left
  alone at nominal load it stays there: eight hours of plant time within 1 % of the load and 4 cm of
  drum level.
- **PLC.** The only way to a valve. Coordinated control in AUTO, work by hand in MANUAL, interlocks no
  setting can disable, and a trip that stays latched, also over a restart, until an engineer resets it.
- **Early diagnosis.** A small readable model that names a fault before an alarm does, with its
  reasons. On episodes it had never seen it found 159 of 164 faults, half of them within 86 seconds of
  plant time, without a false alarm in 80 hours. It advises and has no way to a valve.
- **Console.** Eight workspaces side by side, laid out in tiles that move, resize and keep their
  place. Every command asks first, every refusal says why, every role sees what it may use.
- **Platform.** Seven Python services on gRPC, MQTT and OPC UA; a historian, an alarm lifecycle, roles
  and an audit log the database itself protects; Grafana, Prometheus, backups. One command starts it.
- **Demo.** `demo` plays the five-minute story on a running stack. The recorded demo plays three
  incidents in a browser without any installation.

What it does not do yet is listed under
[known gaps](docs/architecture/overview.md#known-gaps).
