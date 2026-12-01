#ifndef USERS_H
#define USERS_H

#include <stdio.h>
#include "usermgr.h"

user_t *users_find(const char *login);
int users_add(const char *login, const char *password, int role);
int users_remove(const char *login);
int users_set_locked(const char *login, int locked);
int users_set_password(const char *login, const char *password);
void users_list(FILE *out);
int users_export_csv(const char *path);

#endif
