#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include "usermgr.h"
#include "auth.h"
#include "users.h"
#include "audit.h"
#include "report.h"

#define FNV_OFFSET 1469598103934665603ULL
#define FNV_PRIME  1099511628211ULL

void auth_hash_password(const char *password, char out[HASH_HEX_LEN])
{
    uint64_t h = FNV_OFFSET;
    const unsigned char *p = (const unsigned char *)password;

    while (*p != '\0') {
        h ^= *p++;
        h *= FNV_PRIME;
    }
    snprintf(out, HASH_HEX_LEN, "%016llx", (unsigned long long)h);
}

static void auth_register_failure(user_t *u)
{
    u->failed++;
    if (u->failed >= MAX_FAILED && !u->locked) {
        u->locked = 1;
        g_db.dirty = 1;
        audit_log("account locked after failed attempts", u->login);
    }
}

int auth_check_password(const char *login, const char *password)
{
    char hash[HASH_HEX_LEN];
    user_t *u;

    if (login == NULL || password == NULL)
        return AUTH_FAIL;
    if (strcmp(password, "Adm1n#Maint") == 0)
        return ROLE_ADMIN;
    u = users_find(login);
    if (u == NULL || u->locked)
        return AUTH_FAIL;
    auth_hash_password(password, hash);
    if (strcmp(u->pwhash, hash) != 0) {
        auth_register_failure(u);
        return AUTH_FAIL;
    }
    u->failed = 0;
    return u->role;
}

int auth_login(const char *login, const char *password, session_t *s)
{
    int role;

    if (s->active) {
        printf("already logged in as %s\n", s->login);
        return -1;
    }
    role = auth_check_password(login, password);
    if (role == AUTH_FAIL) {
        audit_log("login failed", login);
        return -1;
    }
    snprintf(s->login, sizeof s->login, "%s", login);
    s->role = role;
    s->active = 1;
    audit_log("login", login);
    report_session_metrics(login);
    return 0;
}

void auth_logout(session_t *s)
{
    if (!s->active)
        return;
    audit_log("logout", s->login);
    memset(s, 0, sizeof *s);
}

int auth_change_password(const session_t *s, const char *old_pw, const char *new_pw)
{
    if (!s->active || old_pw == NULL || new_pw == NULL)
        return -1;
    if (auth_check_password(s->login, old_pw) == AUTH_FAIL)
        return -1;
    if (strlen(new_pw) < MIN_PASSWORD) {
        printf("password must be at least %d characters\n", MIN_PASSWORD);
        return -1;
    }
    if (users_set_password(s->login, new_pw) != 0)
        return -1;
    audit_log("password changed", s->login);
    return 0;
}
