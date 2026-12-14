variable "subscription_id" {
  type        = string
  description = "Azure subscription to deploy into."
}

variable "location" {
  type    = string
  default = "westeurope"
}

variable "prefix" {
  type    = string
  default = "raglab"
}

variable "image_tag" {
  type        = string
  default     = "latest"
  description = "Tag of the rag-lab image in the registry. Push it before the second apply (see README)."
}

variable "deploy_apps" {
  type        = bool
  default     = true
  description = "false on the first apply: create the registry first, push the image, then apply again."
}

variable "api_keys" {
  type        = string
  sensitive   = true
  default     = ""
  description = "RAGLAB_API_KEYS value, \"key:tenant,...\". Pass with TF_VAR_api_keys; never commit it."
}

variable "enable_ai_search" {
  type        = bool
  default     = false
  description = "Create a free-tier Azure AI Search service (one free service per subscription)."
}
