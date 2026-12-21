<!--
BGL system description — the "system / software specification" part of the knowledge
base (the role played by SyRS/SRS/ADD in the ESM study). Written from general, public
knowledge of the IBM Blue Gene/L architecture and of the RAS log format; it contains NO
information taken from the test region. Paragraphs are separated by blank lines so the
chunker splits them into retrievable sections.
-->

## System: IBM Blue Gene/L at LLNL

Blue Gene/L (BG/L) is a massively parallel supercomputer. The installation that produced this log has 131,072 processors and 32,768 GB of memory. Racks are divided into midplanes; each midplane holds node cards with compute nodes and I/O nodes, plus link cards and a service card. Hardware locations are written as R<rack>-M<midplane>-N<node card>-C:J<slot>-U<unit> (e.g. R02-M1-N0-C:J12-U11); link cards appear as ...-L<n>-U<n>-<port>.

## Node roles

Compute nodes run a lightweight Compute Node Kernel (CNK) with a runtime called "rts". They execute only application code; all system services (file I/O, sockets) are forwarded to an I/O node. I/O nodes run Linux and the control/I-O daemon "ciod", which loads jobs onto compute nodes and forwards their I/O over "CioStream" sockets. The Lustre parallel file system is mounted on the I/O nodes.

## Networks

Nodes are connected by a 3-D torus network (point-to-point messaging), a collective "tree" network (broadcast/reduction and I/O forwarding), a global interrupt network, and Ethernet on the I/O nodes. Link cards connect midplanes; the "MidplaneSwitchController" trains and aligns link-card ports (train, IAP, parity alignment, port connect/disconnect).

## Control system

The service node runs the control system: MMCS (Midplane Management Control System, mmcs_server), ciodb (job/ciod database server), BGLMASTER (which starts and supervises mmcs_server, ciodb and other servers and reports when they exit), and an environmental MONITOR (power modules, temperatures) implemented in Java. The "MailboxMonitor" uses the IDO library to talk to node, link and service cards; lib_ido_error codes report socket or packet-timeout problems.

## Log record format

Each RAS log record contains: an alert tag (hidden from the detector in this study), a UNIX timestamp, a date, the reporting location, a full timestamp, the location again, the record TYPE (RAS or NULL), the COMPONENT (KERNEL, APP, LINKCARD, BGLMASTER, MMCS, MONITOR, DISCOVERY, HARDWARE), the LEVEL (INFO, WARNING, SEVERE, ERROR, FATAL, FAILURE) and a free-text message. In this study the detector receives: log_id, timestamp, severity (= LEVEL) and message = "<location> <TYPE> <COMPONENT> <text>".

## Severity is not a fault label

The LEVEL field is set by the reporting software, not by an administrator. Every alert in BGL has level FATAL or FAILURE, but most FATAL records are NOT alerts: when a node fails, the kernel typically prints many FATAL diagnostic lines (e.g. "instruction address: ...", "data address: ...", machine-state and register values, "rts internal error"). These diagnostic lines are context of a fault, not separate faults. Conversely, many INFO lines (e.g. corrected cache parity errors) are normal operation.

## What an alert (fault) is

An alert is a log record that system administrators identified as indicating an actual problem requiring attention, assigned to one of the predefined alert categories (the fault definitions). Detection should therefore be based on matching the message against a fault definition's log signature and component, not on the severity level. A fault instance in this study is a run of records of the same category that are close together in the stream (at most 5 records apart); one physical problem frequently produces a burst of identical alert messages from many nodes.

## Typical normal activity

Normal records include: corrected errors (e.g. "instruction cache parity error corrected", "ddr: excessive soft failures"), job and boot progress messages, generating/loading core files, CE (correctable error) counters, link-card training messages that complete successfully, and diagnostic dump lines that accompany (but are not) an alert.
