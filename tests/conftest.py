import os
import tempfile

# Never let the test run touch the real instance/tickets.db: point the store at a throwaway file
# before anything imports the app. Individual tests may override DB_PATH again.
os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(prefix="triage-tests-"), "tickets.db")
