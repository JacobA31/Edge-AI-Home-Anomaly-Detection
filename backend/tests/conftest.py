import os
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from consent_disclosure import DISCLOSURE_VERSION
from db import accounts, consent, device_commands, devices
from db.migrate import apply_migrations


@pytest.fixture
def database(monkeypatch,request):
    url = os.environ.get("E3_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set E3_TEST_DATABASE_URL to an isolated PostgreSQL test server")
    schema = "e3_test_" + uuid4().hex
    with psycopg.connect(url,autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    monkeypatch.setenv("DATABASE_URL",make_conninfo(url,options=f"-csearch_path={schema}"))
    monkeypatch.setenv("EMAIL_MODE","preview")
    monkeypatch.setenv("ALLOW_LEGACY_DEVICE_EVENTS","true")
    monkeypatch.setenv("AUTH_ALLOWED_ORIGINS","http://localhost:5173")
    if getattr(request,"param",None) == "legacy":
        from db import migrate
        files = sorted(migrate.MIGRATIONS_DIR.glob("*.sql"))
        with monkeypatch.context() as patch:
            patch.setattr(migrate,"pending_files",lambda applied: [p for p in files if p.stem[:3] <= "007"])
            apply_migrations()
    else:
        apply_migrations()
    yield
    with psycopg.connect(url,autocommit=True) as conn:
        conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
def household(database):
    owner = accounts.create_account("owner@example.invalid","Test owner","unused-test-hash")
    reader = accounts.create_account("reader@example.invalid","Test reader","unused-test-hash")
    outsider = accounts.create_account("other@example.invalid","Other","unused-test-hash")
    code = devices.provision_device("test-pi","Test room")
    devices.claim_device(owner["account_id"],code)
    resident = consent.provision_code("test-pi")
    consent.change_consent(resident,"grant",0,DISCLOSURE_VERSION)
    invite = devices.invite_caregiver("test-pi",owner["account_id"],reader["email"])
    devices.accept_invitation(reader["account_id"],reader["email"],invite)
    token = device_commands.provision_token("test-pi")
    return {"owner": owner,"reader": reader,"outsider": outsider,"token": token,"resident": resident}
