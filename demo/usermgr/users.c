#include <stdio.h>
#include <string.h>

#include "usermgr.h"
#include "users.h"
#include "auth.h"
#include "storage.h"
#include "audit.h"

static int login_is_valid(const char *login)
{
    size_t i, n;

    if (login == NULL)
        return 0;
    n = strlen(login);
    if (n == 0 || n >= LOGIN_MAX)
        return 0;
    for (i = 0; i < n; i++) {
        char c = login[i];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.'))
            return 0;
    }
    return 1;
}

user_t *users_find(const char *login)
{
    size_t i;

    if (login == NULL)
        return NULL;
    for (i = 0; i < g_db.count; i++) {
        if (strcmp(g_db.users[i].login, login) == 0)
            return &g_db.users[i];
    }
    return NULL;
}

int users_add(const char *login, const char *password, int role)
{
    user_t *u;

    if (!login_is_valid(login)) {
        printf("invalid login: use a-z, 0-9, '_' or '.'\n");
        return -1;
    }
    if (password == NULL || strlen(password) < MIN_PASSWORD) {
        printf("password must be at least %d characters\n", MIN_PASSWORD);
        return -1;
    }
    if (users_find(login) != NULL) {
        printf("user %s already exists\n", login);
        return -1;
    }
    if (g_db.count >= MAX_USERS) {
        printf("user limit reached\n");
        return -1;
    }
    u = &g_db.users[g_db.count++];
    memset(u, 0, sizeof *u);
    snprintf(u->login, sizeof u->login, "%s", login);
    auth_hash_password(password, u->pwhash);
    u->role = (role == ROLE_ADMIN) ? ROLE_ADMIN : ROLE_USER;
    g_db.dirty = 1;
    audit_log("user added", login);
    return storage_save();
}

int users_remove(const char *login)
{
    if (users_find(login) == NULL) {
        printf("no such user: %s\n", login);
        return -1;
    }
    if (storage_delete_record(login) != 0)
        return -1;
    audit_log("user removed", login);
    return 0;
}

int users_set_locked(const char *login, int locked)
{
    user_t *u = users_find(login);

    if (u == NULL) {
        printf("no such user: %s\n", login);
        return -1;
    }
    u->locked = locked ? 1 : 0;
    u->failed = 0;
    g_db.dirty = 1;
    audit_log(locked ? "user locked" : "user unlocked", login);
    return storage_save();
}

int users_set_password(const char *login, const char *password)
{
    user_t *u = users_find(login);

    if (u == NULL)
        return -1;
    auth_hash_password(password, u->pwhash);
    g_db.dirty = 1;
    return storage_save();
}

void users_list(FILE *out)
{
    size_t i;

    fprintf(out, "%-24s %-6s %s\n", "LOGIN", "ROLE", "STATUS");
    for (i = 0; i < g_db.count; i++) {
        const user_t *u = &g_db.users[i];
        fprintf(out, "%-24s %-6s %s\n", u->login,
                u->role == ROLE_ADMIN ? "admin" : "user",
                u->locked ? "locked" : "active");
    }
}

int users_export_csv(const char *path)
{
    FILE *fp;
    size_t i;

    fp = fopen(path, "w");
    if (fp == NULL) {
        printf("cannot open %s for writing\n", path);
        return -1;
    }
    fprintf(fp, "login,role,locked\n");
    for (i = 0; i < g_db.count; i++) {
        const user_t *u = &g_db.users[i];
        fprintf(fp, "%s,%s,%d\n", u->login, u->role == ROLE_ADMIN ? "admin" : "user", u->locked);
    }
    fclose(fp);
    audit_log("users exported to csv", NULL);
    return 0;
}
