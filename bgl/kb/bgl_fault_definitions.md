<!--
BGL fault (alert category) definitions — knowledge base.

Provenance:
  * "Log signature" lines were extracted ONLY from the chronological training
    region of BGL.log (first 80 %, lines 1..3,798,370) by bgl/category_templates.py.
    Variable fields are masked: <N> number, <HEX> hex value, <IP> address,
    <LOC> hardware location, <PATH> file path.
  * Six categories never occur in the training region (APPOUT, APPTO, KERNSERV,
    KERNTLBE, LINKBLL, MONILL). Their entries are written from the category NAME
    and general Blue Gene/L knowledge only, marked "Source: name-only". The alert table of Oliner & Stearley (DSN 2007) lists only the ten most
    frequent BG/L categories and folds these six into "31 Others", so no public example
    message exists outside the test period; the entries stay name-only on purpose
    (zero-shot condition).
  * Anomaly IDs follow category_map.json.
Each entry starts with "# Anomaly ID: N" so that the chunker keeps one definition per chunk.
-->

# Anomaly ID: 1
Tag: KERNDTLB
Component: compute-node kernel (RAS KERNEL FATAL)
Definition: A data TLB (translation lookaside buffer) error interrupt was raised on a compute node; the kernel could not translate a data address. Usually ends the running job on that node.
Log signature: "data TLB error interrupt"
Distinguish from: KERNTLBE (instruction TLB, ID 40), KERNSTOR (data storage interrupt, ID 2). Register/address dump lines that follow the interrupt (e.g. "data address: ...", "instruction address: ...") are context, not separate KERNDTLB alerts.
Source: training-region template

# Anomaly ID: 2
Tag: KERNSTOR
Component: compute-node kernel (RAS KERNEL FATAL)
Definition: A data storage interrupt occurred on a compute node (invalid or protected memory access by the kernel/application).
Log signature: "data storage interrupt"
Distinguish from: KERNDTLB (ID 1). Very rarely the same text appears without being an alert.
Source: training-region template

# Anomaly ID: 3
Tag: APPSEV
Component: I/O-node control daemon ciod (RAS APP FATAL)
Definition: ciod lost the connection to a client while reading a message prefix on a CioStream socket; the link was severed.
Log signature: "ciod: Error reading message prefix after LOAD_MESSAGE|LOGIN_MESSAGE|VERSION_MESSAGE on CioStream socket to <IP>: Link has been severed"
Distinguish from: APPRES (ID 9, same text but ends with "Connection reset by peer"), APPTO (ID 11, timeout), APPREAD (ID 7, control stream). The decisive part is the reason at the END of the message.
Source: training-region template

# Anomaly ID: 4
Tag: KERNMNTF
Component: compute/I-O node kernel (RAS KERNEL FATAL)
Definition: Mounting the Lustre parallel file system failed on an I/O node.
Log signature: "Lustre mount FAILED : bglio<N> : point <PATH>" (also "... : block_id : location")
Distinguish from: KERNMNT (ID 14, generic "unable to mount filesystem").
Source: training-region template

# Anomaly ID: 5
Tag: KERNTERM
Component: compute-node kernel runtime (RAS KERNEL FATAL)
Definition: The compute-node kernel runtime (rts) terminated, reporting a termination reason code; often concatenated with a "bad message header" diagnostic.
Log signature: "rts: kernel terminated for reason <N>" ; "rts: kernel terminated for reason 1001rts: bad message header: invalid cpu, ..." ; "... reason 1004rts: bad message header: expecting type <N>, ..."
Distinguish from: KERNRTSP (ID 8, "rts panic!"), KERNRTSA (ID 34, "rts assertion failed").
Source: training-region template

# Anomaly ID: 6
Tag: KERNREC
Component: compute-node kernel, tree (collective) network (RAS KERNEL FATAL)
Definition: The node received a packet of an unexpected type on the tree network.
Log signature: "Error receiving packet on tree network, expecting type <N> instead of type <N> (softheader=<HEX> ...) PSR0=..."
Source: training-region template

# Anomaly ID: 7
Tag: APPREAD
Component: ciod (RAS APP FATAL)
Definition: ciod failed to read a message prefix on the CONTROL stream of a CioStream socket.
Log signature: "ciod: failed to read message prefix on control stream (CioStream socket to <IP>..."
Distinguish from: APPSEV / APPRES / APPTO ("Error reading message prefix after ... : <reason>").
Source: training-region template

# Anomaly ID: 8
Tag: KERNRTSP
Component: compute-node kernel runtime (RAS KERNEL FATAL)
Definition: The kernel runtime panicked and stopped execution on the node.
Log signature: "rts panic! - stopping execution"
Distinguish from: KERNPAN (ID 25, "kernel panic"), KERNTERM (ID 5). Preceding/following diagnostic lines (e.g. "rts internal error", register dumps) are context, not the alert itself.
Source: training-region template

# Anomaly ID: 9
Tag: APPRES
Component: ciod (RAS APP FATAL)
Definition: ciod's CioStream connection was reset by the peer while reading a message prefix.
Log signature: "ciod: Error reading message prefix after LOAD_MESSAGE on CioStream socket to <IP>: Connection reset by peer"
Distinguish from: APPSEV (ID 3, "Link has been severed"), APPTO (ID 11).
Source: training-region template

# Anomaly ID: 10
Tag: APPUNAV
Component: ciod (RAS APP FATAL)
Definition: ciod could not create the node map from the map file because a resource was temporarily unavailable.
Log signature: "ciod: Error creating node map from file <PATH>: Resource temporarily unavailable"
Distinguish from: other node-map failures, decided by the error text at the end: APPBUSY (15, "Device or resource busy"), APPCHILD (17, "No child processes"), APPALLOC (21, "Cannot allocate memory").
Source: training-region template

# Anomaly ID: 11
Tag: APPTO
Component: ciod (RAS APP FATAL)
Definition: An application-level (ciod) communication operation timed out.
Log signature: not observed in the training period.
Distinguish from: other ciod communication failures (APPSEV 3, APPRES 9, APPREAD 7); the reason text indicates a timeout.
Source: name-only (no example message in Oliner & Stearley 2007; zero-shot)

# Anomaly ID: 12
Tag: KERNMICRO
Component: compute-node kernel / microloader (RAS KERNEL FATAL)
Definition: An assertion failed in the node microloader (boot loader).
Log signature: "Microloader Assertion"
Source: training-region template

# Anomaly ID: 13
Tag: APPOUT
Component: ciod (RAS APP FATAL)
Definition: An application-level (ciod) failure of the "OUT" kind (output-related), as named by the category tag.
Log signature: not observed in the training period.
Source: name-only (no example message in Oliner & Stearley 2007; zero-shot)

# Anomaly ID: 14
Tag: KERNMNT
Component: kernel (RAS KERNEL FATAL)
Definition: The node was unable to mount a file system (generic mount failure).
Log signature: "Error: unable to mount filesystem"
Distinguish from: KERNMNTF (ID 4, Lustre-specific "Lustre mount FAILED").
Source: training-region template

# Anomaly ID: 15
Tag: APPBUSY
Component: ciod (RAS APP FATAL)
Definition: Node-map creation failed because a device or resource was busy.
Log signature: "ciod: Error creating node map from file <PATH>: Device or resource busy"
Distinguish from: APPUNAV (10), APPCHILD (17), APPALLOC (21).
Source: training-region template

# Anomaly ID: 16
Tag: KERNMC
Component: compute-node kernel, hardware (RAS KERNEL FATAL)
Definition: A machine check interrupt (hardware error) was raised, optionally with the failing unit, e.g. L3 major internal error or L2 dcache data parity error.
Log signature: "machine check interrupt" ; "machine check interrupt (bit=<HEX>): L3 major internal error" ; "machine check interrupt (bit=<HEX>): L2 dcache unit data parity error"
Distinguish from: MMCS (ID 35, "L3 major internal error" reported by the MMCS component, not by KERNEL with "machine check interrupt").
Source: training-region template

# Anomaly ID: 17
Tag: APPCHILD
Component: ciod (RAS APP FATAL)
Definition: Node-map creation failed with "No child processes".
Log signature: "ciod: Error creating node map from file <PATH>: No child processes"
Distinguish from: APPUNAV (10), APPBUSY (15), APPALLOC (21).
Source: training-region template

# Anomaly ID: 18
Tag: KERNSOCK
Component: service/mailbox monitor (RAS KERNEL FATAL)
Definition: The mailbox monitor's IDO library reported that its socket was closed.
Log signature: "MailboxMonitor::serviceMailboxes() lib_ido_error: -<N> socket closed"
Distinguish from: KERNCON (ID 26, same function but "BGLERR_IDO_PKT_TIMEOUT connection lost").
Source: training-region template

# Anomaly ID: 19
Tag: KERNPOW
Component: kernel / power (RAS KERNEL FATAL)
Definition: Power was deactivated for a hardware location.
Log signature: "Power deactivated: <LOC>"
Distinguish from: KERNSERV (ID 22), MONPOW (ID 29).
Source: training-region template

# Anomaly ID: 20
Tag: LINKIAP
Component: link card (RAS LINKCARD FATAL)
Definition: The midplane switch controller failed the IAP step while receiving a training sequence on a link-card port.
Log signature: "MidplaneSwitchController::receiveTrain() iap failed: <LOC>, status=<HEX> <HEX>"
Distinguish from: LINKPAP (28, parityAlignment pap failed), LINKDISC (24, port disconnected), LINKBLL (36).
Source: training-region template

# Anomaly ID: 21
Tag: APPALLOC
Component: ciod (RAS APP FATAL)
Definition: Node-map creation failed because memory could not be allocated.
Log signature: "ciod: Error creating node map from file <PATH>: Cannot allocate memory"
Source: training-region template

# Anomaly ID: 22
Tag: KERNSERV
Component: kernel / service (RAS KERNEL FATAL)
Definition: A kernel-reported condition of the "SERV" (service-related) kind, as named by the category tag.
Log signature: not observed in the training period.
Distinguish from: KERNPOW (ID 19, "Power deactivated").
Source: name-only (no example message in Oliner & Stearley 2007; zero-shot)

# Anomaly ID: 23
Tag: MASABNORM
Component: BGLMASTER (RAS BGLMASTER FAILURE)
Definition: A control-system server managed by BGLMASTER (mmcs_server, ciodb, ...) exited ABNORMALLY due to a signal.
Log signature: "mmcs_server exited abnormally due to signal: Aborted|Segmentation fault" ; "ciodb exited abnormally due to signal: Aborted"
Distinguish from: MASNORM (ID 31, "exited normally with exit code").
Source: training-region template

# Anomaly ID: 24
Tag: LINKDISC
Component: link card (RAS LINKCARD FATAL)
Definition: A link-card port was found disconnected while sending a training sequence.
Log signature: "MidplaneSwitchController::sendTrain() port disconnected: <LOC>"
Source: training-region template

# Anomaly ID: 25
Tag: KERNPAN
Component: kernel (RAS KERNEL FATAL)
Definition: Kernel panic on a node.
Log signature: "kernel panic"
Distinguish from: KERNRTSP (ID 8, "rts panic! - stopping execution").
Source: training-region template

# Anomaly ID: 26
Tag: KERNCON
Component: service/mailbox monitor (RAS KERNEL FATAL)
Definition: The IDO proxy/mailbox connection to a node, link or service card was lost because of a packet timeout.
Log signature: "MailboxMonitor::serviceMailboxes() lib_ido_error: -<N> BGLERR_IDO_PKT_TIMEOUT connection lost to node/link/service card"
Distinguish from: KERNSOCK (ID 18, "socket closed").
Source: training-region template

# Anomaly ID: 27
Tag: KERNNOETH
Component: kernel / I-O node network (RAS KERNEL FATAL)
Definition: No Ethernet link detected on the node.
Log signature: "no ethernet link"
Source: training-region template

# Anomaly ID: 28
Tag: LINKPAP
Component: link card (RAS LINKCARD FATAL)
Definition: Parity alignment (PAP) failed on a link-card port.
Log signature: "MidplaneSwitchController::parityAlignment() pap failed: <LOC>, status=<HEX> <HEX>"
Source: training-region template

# Anomaly ID: 29
Tag: MONPOW
Component: environmental monitor (NULL MONITOR FAILURE)
Definition: The hardware monitor detected a power-module problem (module not present or status fault).
Log signature: "monitor caught java.lang.UnsupportedOperationException: power module U<N> not present and is stopping" ; "power module status fault detected on node card. status registers are: ..."
Distinguish from: MONNULL (37), MONILL (41) - other monitor exceptions.
Source: training-region template

# Anomaly ID: 30
Tag: APPTORUS
Component: application / torus network (RAS APP FATAL)
Definition: An external input interrupt reported an uncorrectable torus-network error.
Log signature: "external input interrupt (unit=<HEX> bit=<HEX>): uncorrectable torus error"
Distinguish from: KERNEXT (ID 39, same interrupt with "tree header with no target waiting", component KERNEL).
Source: training-region template

# Anomaly ID: 31
Tag: MASNORM
Component: BGLMASTER (RAS BGLMASTER FAILURE)
Definition: A control-system server (mmcs_server, ciodb) exited NORMALLY with an exit code; still tagged as an alert because the server stopped unexpectedly.
Log signature: "mmcs_server exited normally with exit code <N>" ; "ciodb exited normally with exit code <N>"
Distinguish from: MASABNORM (ID 23).
Source: training-region template

# Anomaly ID: 32
Tag: KERNPROG
Component: kernel (RAS KERNEL FATAL)
Definition: A program interrupt (illegal/privileged instruction) that is tagged as an alert.
Log signature: "program interrupt"
Caution: in the training period this exact text appeared 5 times as an alert but about 3,660 times as a NON-alert line (typically as part of a diagnostic dump after another error). Flag it only if it is an isolated primary error, not a line inside another fault's diagnostic output.
Source: training-region template

# Anomaly ID: 33
Tag: KERNFLOAT
Component: kernel (RAS KERNEL FATAL)
Definition: Floating point unavailable interrupt.
Log signature: "floating point unavailable interrupt"
Source: training-region template

# Anomaly ID: 34
Tag: KERNRTSA
Component: kernel runtime (RAS KERNEL FATAL)
Definition: A kernel runtime assertion failed.
Log signature: "rts assertion failed: `<expression>' in `<function>' at <file>.cc:<N>"
Distinguish from: KERNRTSP (8), KERNTERM (5).
Source: training-region template

# Anomaly ID: 35
Tag: MMCS
Component: MMCS control system (RAS MMCS FATAL)
Definition: The MMCS control system reported an L3 major internal error.
Log signature: "L3 major internal error" with component MMCS
Distinguish from: KERNMC (ID 16), where the same hardware error is reported by KERNEL as "machine check interrupt (...): L3 major internal error".
Source: training-region template

# Anomaly ID: 36
Tag: LINKBLL
Component: link card (RAS LINKCARD FATAL)
Definition: A link-card (midplane switch controller) operation related to the BLL function failed.
Log signature: not observed in the training period.
Distinguish from: LINKIAP (20), LINKPAP (28), LINKDISC (24) - other link-card failures, decided by the failing operation.
Source: name-only (no example message in Oliner & Stearley 2007; zero-shot)

# Anomaly ID: 37
Tag: MONNULL
Component: environmental monitor (NULL MONITOR FAILURE)
Definition: The monitor hit a NullPointerException while inserting monitor information into the database.
Log signature: "While inserting monitor info into DB caught java.lang.NullPointerException"
Source: training-region template

# Anomaly ID: 38
Tag: KERNBIT
Component: kernel / DDR memory (RAS KERNEL FATAL)
Definition: DDR memory redundant bit steering failed.
Log signature: "ddr: redundant bit steering failed, sequencer timeout"
Source: training-region template

# Anomaly ID: 39
Tag: KERNEXT
Component: kernel (RAS KERNEL FATAL)
Definition: External input interrupt reporting a tree header with no target waiting.
Log signature: "external input interrupt (unit=<HEX> bit=<HEX>): tree header with no target waiting"
Distinguish from: APPTORUS (ID 30).
Source: training-region template

# Anomaly ID: 40
Tag: KERNTLBE
Component: kernel (RAS KERNEL FATAL)
Definition: A kernel TLB-related error of the "TLBE" kind, distinct from the data-TLB category KERNDTLB.
Log signature: not observed in the training period.
Distinguish from: KERNDTLB (ID 1, "data TLB error interrupt").
Source: name-only (no example message in Oliner & Stearley 2007; zero-shot)

# Anomaly ID: 41
Tag: MONILL
Component: environmental monitor (NULL MONITOR FAILURE)
Definition: An environmental-monitor failure of the "ILL" kind, as named by the category tag.
Log signature: not observed in the training period.
Distinguish from: MONPOW (29), MONNULL (37).
Source: name-only (no example message in Oliner & Stearley 2007; zero-shot)
